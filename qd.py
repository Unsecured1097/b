import numpy as np
import pandas as pd
from scipy.optimize import minimize
from typing import Dict, Union, Tuple, Optional, List
import warnings
import cvxpy as cp


class BarraTargetExposureOptimizer:
    """
    Optimizes a portfolio to achieve target style exposures using a Barra-like
    risk model.

    The optimization works by finding the optimal weights for a set of "model portfolios" (W)
    to add to an initial portfolio (initial_values), minimizing the squared difference
    between the resulting portfolio's factor exposures and the desired target exposures.
    """

    def __init__(
            self,
            initial_values: Union[pd.DataFrame, np.ndarray],
            W: np.ndarray,
            F: np.ndarray,
            price: np.ndarray,
            tickers: Optional[List[str]] = None,
            factor_names: Optional[List[str]] = None,
    ):
        """
        Initializes the optimizer.

        Parameters:
        -----------
        initial_values : pd.DataFrame or np.ndarray (N,)
            The initial portfolio holdings, as market values (not weights).
            If a DataFrame, the index is used for tickers.
        W : np.ndarray (N, n_models)
            The model portfolio matrix. Each column is a portfolio.
        F : np.ndarray (N, K)
            The factor exposure matrix for the assets (assets x factors).
        price : np.ndarray (N,)
            The price of each asset.
        tickers : List[str], optional
            List of asset tickers. Used if initial_values is a NumPy array.
        factor_names : List[str], optional
            List of factor names, corresponding to the columns of F.
        """
        # --- Input Preprocessing and Validation ---
        if isinstance(initial_values, pd.DataFrame):
            self.tickers = initial_values.index.tolist() if tickers is None else tickers
            v = initial_values.values.flatten()
        else:
            v = np.array(initial_values).flatten()
            self.tickers = tickers or [f"Stock_{i}" for i in range(len(v))]

        self.initial_values = v
        self.W = np.array(W)
        self.F = np.array(F)
        self.price = np.array(price)
        self.N = len(v)
        self.n_models = W.shape[1]
        self.K = F.shape[1]

        # Use provided factor names or generate default ones
        self.factor_names = factor_names or [f"Factor_{i}" for i in range(self.K)]

        # Create a factor name to index map for efficient lookups (O(1))
        self.factor_map = {name: i for i, name in enumerate(self.factor_names)}

        # --- Dimension Checks ---
        if self.W.shape[0] != self.N:
            raise ValueError(f"Rows in W ({self.W.shape[0]}) must match number of assets N ({self.N}).")
        if self.F.shape[0] != self.N:
            raise ValueError(f"Rows in F ({self.F.shape[0]}) must match number of assets N ({self.N}).")
        if len(self.price) != self.N:
            raise ValueError(f"Length of price ({len(self.price)}) must match number of assets N ({self.N}).")
        if self.F.shape[1] != len(self.factor_names):
            raise ValueError(
                f"Columns in F ({self.F.shape[1]}) must match number of factors K ({len(self.factor_names)}).")

        # Calculate and store the initial portfolio's factor exposures
        self.f_current = self._calculate_exposure(self.initial_values)

    def _calculate_gmv(self, portfolio_values: np.ndarray) -> float:
        """Calculates the Gross Market Value (GMV) of a portfolio."""
        return np.sum(np.abs(portfolio_values))

    def _calculate_exposure(self, portfolio_values: np.ndarray) -> np.ndarray:
        """Calculates the style factor exposures of a portfolio."""
        gmv = self._calculate_gmv(portfolio_values)
        if gmv == 0:
            return np.zeros(self.K)

        normalized_weights = portfolio_values / gmv
        return self.F.T @ normalized_weights

    def _objective_function(self, x: np.ndarray, f_target: Dict[str, float]) -> float:
        """Objective function: Minimize squared error to target exposures."""
        v_final = self.initial_values + self.W @ x
        f_final = self._calculate_exposure(v_final)

        objective = 0.0
        for factor_name, target_value in f_target.items():
            factor_idx = self.factor_map.get(factor_name)
            if factor_idx is None:
                # Warn if a target factor is not in the model and skip it.
                warnings.warn(f"Target factor '{factor_name}' not in model; ignoring.")
                continue
            objective += (f_final[factor_idx] - target_value) ** 2

        return objective

    def _constraint_non_target_factors(
            self, x: np.ndarray, f_target: Dict[str, float], tolerance: float
    ) -> np.ndarray:
        """Constraint: Keep non-target factor exposures within a tolerance. (Vectorized)"""
        v_final = self.initial_values + self.W @ x
        f_final = self._calculate_exposure(v_final)

        non_target_indices = [
            i for i, name in enumerate(self.factor_names) if name not in f_target
        ]

        if not non_target_indices:
            return np.array([])  # No constraints to apply

        # Vectorized constraint: tolerance - |delta_exposure| >= 0
        diff = f_final[non_target_indices] - self.f_current[non_target_indices]
        return tolerance - np.abs(diff)

    def _constraint_long_only(self, x: np.ndarray) -> np.ndarray:
        """Constraint: All final portfolio values must be non-negative."""
        v_final = self.initial_values + self.W @ x
        return v_final  # Constraint is v_final >= 0

    def optimize_portfolio(
            self,
            f_target: Dict[str, float],
            tolerance: float = 0.01,
            long_only: bool = True,
            x_bounds: Optional[Tuple[float, float]] = (-1.0, 1.0),
            method: str = 'SLSQP',
    ) -> Dict:
        """
        Runs the portfolio optimization.

        Parameters:
        -----------
        f_target : dict
            Dictionary of target style exposures, e.g., {"beta": 0.5, "size": -0.3}.
        tolerance : float
            The allowed absolute change for non-target factor exposures.
        long_only : bool
            If True, enforces a long-only constraint on the final portfolio.
        x_bounds : tuple, optional
            The (min, max) bounds for the weights of the model portfolios.
            Set to (None, None) for unbounded.
        method : str
            The optimization algorithm to use (see scipy.optimize.minimize).

        Returns:
        --------
        dict : A dictionary containing the optimization results.
        """
        x0 = np.zeros(self.n_models)
        bounds = [x_bounds] * self.n_models if x_bounds is not None else None

        constraints = []
        if tolerance is not None and tolerance > 0:
            constraints.append({
                'type': 'ineq',
                'fun': self._constraint_non_target_factors,
                'args': (f_target, tolerance)
            })

        if long_only:
            constraints.append({
                'type': 'ineq',
                'fun': self._constraint_long_only
            })

        try:
            result = minimize(
                fun=self._objective_function,
                x0=x0,
                args=(f_target,),
                method=method,
                bounds=bounds,
                constraints=constraints,
                options={'disp': False, 'maxiter': 1000}
            )

            if not result.success:
                warnings.warn(f"Optimization failed to converge: {result.message}")

            x_optimal = result.x
            v_final = self.initial_values + self.W @ x_optimal
            f_final = self._calculate_exposure(v_final)
            gmv_final = self._calculate_gmv(v_final)
            # Avoid division by zero for price
            shares = np.divide(v_final, self.price, out=np.zeros_like(v_final), where=self.price != 0)

            return {
                'success': result.success,
                'message': result.message,
                'objective_value': result.fun,
                'x_optimal': x_optimal,
                'v_final': v_final,
                'f_final': f_final,
                'f_current': self.f_current,
                'gmv_final': gmv_final,
                'shares': shares,
                'portfolio_df': pd.DataFrame({
                    'ticker': self.tickers,
                    'original_value': self.initial_values,
                    'final_value': v_final,
                    'price': self.price,
                    'shares': shares
                }),
                'exposure_df': pd.DataFrame({
                    'factor': self.factor_names,
                    'current_exposure': self.f_current,
                    'final_exposure': f_final,
                    'target_exposure': [f_target.get(factor, np.nan) for factor in self.factor_names]
                })
            }

        except Exception as e:
            return {
                'success': False,
                'message': f"An error occurred during optimization: {str(e)}",
                'error': e
            }

    def get_portfolio_summary(self, result: Dict) -> str:
        """Returns a formatted string summary of the optimization result."""
        if not result.get('success', False):
            return f"Optimization Failed: {result.get('message', 'No message.')}"

        summary = [
            "=== Portfolio Optimization Summary ===",
            f"Success: {result['success']}",
            f"Message: {result['message']}",
            f"Objective Value: {result['objective_value']:.6f}",
            f"Final GMV: {result['gmv_final']:.4f}",
            "",
            "--- Style Exposure Comparison ---"
        ]

        exposure_df = result['exposure_df']
        for _, row in exposure_df.iterrows():
            factor, current, final, target = row['factor'], row['current_exposure'], row['final_exposure'], row[
                'target_exposure']
            if pd.isna(target):
                summary.append(f"{factor:>10}: {current:>8.4f} -> {final:>8.4f} (Change: {final - current:>+8.4f})")
            else:
                summary.append(
                    f"{factor:>10}: {current:>8.4f} -> {final:>8.4f} (Target: {target:>8.4f}, Diff: {final - target:>+8.4f})")

        summary.append("\n--- Top 10 Portfolio Value Changes ---")
        portfolio_df = result['portfolio_df']
        portfolio_df['value_change'] = portfolio_df['final_value'] - portfolio_df['original_value']
        # Sort by the absolute value of the change to see the largest trades
        top_changes = portfolio_df.reindex(portfolio_df['value_change'].abs().nlargest(10).index)

        for _, row in top_changes.iterrows():
            if abs(row['value_change']) > 1e-6:  # Ignore negligible changes
                summary.append(
                    f"{row['ticker']:>10}: {row['shares']:>10.2f} shares (Value Change: {row['value_change']:>+10.2f})")

        return "\n".join(summary)


class CVXPYTargetExposureOptimizer(BarraTargetExposureOptimizer):
    """
    CVXPYを使用してターゲットエクスポージャー最適化を行うクラス。
    BarraTargetExposureOptimizerを継承し、optimize_portfolioメソッドをオーバーライドします。
    """

    def optimize_portfolio(
            self,
            f_target: Dict[str, float],
            tolerance: float = 0.01,
            long_only: bool = True,
            x_bounds: Optional[Tuple[float, float]] = (-1.0, 1.0),
            solver: str = 'OSQP',
            max_iterations: int = 50000,
            solver_eps: float = 1e-6,
    ) -> Dict:
        """
        Runs the portfolio optimization using CVXPY.

        This method is reformulated to avoid division in the objective and
        constraints, which significantly improves numerical stability.
        It minimizes the squared error of un-normalized (value-based) exposures.
        """
        # --- 1. CVXPYの最適化変数を定義 ---
        x = cp.Variable(self.n_models)

        # --- 2. 定数とパラメータを定義 ---
        gmv_initial = self._calculate_gmv(self.initial_values)
        if gmv_initial == 0:
            return {'success': False, 'message': "Initial GMV is zero, cannot optimize."}

        v0 = cp.Constant(self.initial_values)
        W_ = cp.Constant(self.W)
        F_ = cp.Constant(self.F)

        # --- 3. 目的関数を再定式化 (金額ベースでの誤差最小化) ---
        v_final = v0 + W_ @ x
        # 金額ベースのエクスポージャー (F.T @ v)
        f_final_unnormalized = F_.T @ v_final

        target_factor_names = [name for name in f_target if name in self.factor_map]
        if not target_factor_names:
            warnings.warn("No valid target factors found in the model.")
            return {'success': False, 'message': "No valid target factors."}

        target_indices = [self.factor_map[name] for name in target_factor_names]
        # 目標エクスポージャーも金額ベースに変換 (f_target * gmv_initial)
        target_values_unnormalized = gmv_initial * np.array([f_target[name] for name in target_factor_names])

        # 目的: 金額ベースのエクスポージャーと目標値との二乗誤差を最小化
        objective = cp.Minimize(cp.sum_squares(f_final_unnormalized[target_indices] - target_values_unnormalized))

        # --- 4. 制約条件を再定式化 (金額ベース) ---
        constraints = []

        # 非ターゲット因子のエクスポージャー変化を許容範囲内に収める
        if tolerance is not None and tolerance > 0:
            non_target_indices = [i for i, name in enumerate(self.factor_names) if name not in f_target]
            if non_target_indices:
                # 当初ポートフォリオの金額ベースエクスポージャー
                f_curr_unnormalized = F_.T @ v0
                # 金額ベースでの変化量
                delta_exposure_unnormalized = f_final_unnormalized[non_target_indices] - f_curr_unnormalized[non_target_indices]
                # 許容誤差も金額ベースに変換 (tolerance * gmv_initial)
                constraints.append(cp.abs(delta_exposure_unnormalized) <= tolerance * gmv_initial)

        # ロングオンリー制約 (変更なし)
        if long_only:
            constraints.append(v_final >= 0)

        # モデルポートフォリオのウェイト(x)に対する上下限制約 (変更なし)
        if x_bounds:
            min_b, max_b = x_bounds
            if min_b is not None:
                constraints.append(x >= min_b)
            if max_b is not None:
                constraints.append(x <= max_b)

        # --- 5. 最適化問題の定義と実行 ---
        try:
            solver_opts = {
                'max_iter': max_iterations,
                'eps_abs': solver_eps,
                'eps_rel': solver_eps,
                'polish': True,
                'scaling': 10,
                'verbose': False
            }

            problem = cp.Problem(objective, constraints)
            problem.solve(solver=solver, **solver_opts)

            if problem.status not in ["optimal", "optimal_inaccurate"]:
                warnings.warn(f"Optimization failed or was inaccurate: {problem.status}")
                return {'success': False, 'message': f"Solver status: {problem.status}"}

            # --- 6. 結果の整形 (変更なし) ---
            x_optimal = x.value
            if x_optimal is None: # 解が見つからなかった場合
                 return {'success': False, 'message': f"Solver could not find a solution. Status: {problem.status}"}

            v_final_val = self.initial_values + self.W @ x_optimal
            f_final_val = self._calculate_exposure(v_final_val)
            gmv_final_val = self._calculate_gmv(v_final_val)
            shares = np.divide(v_final_val, self.price, out=np.zeros_like(v_final_val), where=self.price != 0)

            return {
                'success': True,
                'message': f"Optimization successful ({problem.status}).",
                'objective_value': problem.value,
                'x_optimal': x_optimal,
                'v_final': v_final_val,
                'f_final': f_final_val,
                'f_current': self.f_current,
                'gmv_final': gmv_final_val,
                'shares': shares,
                'portfolio_df': pd.DataFrame({
                    'ticker': self.tickers,
                    'original_value': self.initial_values,
                    'final_value': v_final_val,
                    'price': self.price,
                    'shares': shares
                }),
                'exposure_df': pd.DataFrame({
                    'factor': self.factor_names,
                    'current_exposure': self.f_current,
                    'final_exposure': f_final_val,
                    'target_exposure': [f_target.get(factor, np.nan) for factor in self.factor_names]
                })
            }

        except Exception as e:
            return {'success': False, 'message': f"An error occurred during optimization: {str(e)}", 'error': e}


# --- Example Usage and Test Function ---

def create_sample_data() -> tuple:
    """Creates sample data for demonstration."""
    np.random.seed(42)
    N = 50  # Number of assets
    n_models = 5  # Number of model portfolios
    K = 4  # Number of factors

    tickers = [f"Stock_{i:02d}" for i in range(N)]
    # Initial portfolio values (e.g., in USD), not weights
    initial_values = np.random.exponential(10000, N)
    W = np.random.normal(0, 1000, (N, n_models))
    F = np.random.normal(0, 1, (N, K))
    price = np.random.uniform(50, 200, N)
    factor_names = ['beta', 'momentum', 'quality', 'size']

    return initial_values, W, F, price, tickers, factor_names


def run_optimization_example():
    """Runs a full optimization example."""
    print("1. Creating sample data...")
    initial_values, W, F, price, tickers, factor_names = create_sample_data()

    print("2. Initializing optimizer...")
    optimizer = BarraTargetExposureOptimizer(
        initial_values=initial_values, W=W, F=F, price=price,
        tickers=tickers, factor_names=factor_names
    )

    print("\nInitial Exposures:")
    for i, factor in enumerate(factor_names):
        print(f"  {factor}: {optimizer.f_current[i]:.4f}")

    print("\n3. Running optimization...")
    f_target = {"beta": 0.5, "size": -0.3}

    # *** FIX: Use a small, realistic tolerance ***
    # A tolerance of 0.05 means non-target factors can't change by more than 0.05
    result = optimizer.optimize_portfolio(
        f_target=f_target,
        tolerance=0.01,
        long_only=True
    )

    print("\n4. Displaying results...")
    print(optimizer.get_portfolio_summary(result))

    return optimizer, result


def run_optimization_example_cvxpy():
    """Runs a full optimization example using the CVXPY optimizer."""
    print("1. Creating sample data...")
    initial_values, W, F, price, tickers, factor_names = create_sample_data()

    print("2. Initializing CVXPY optimizer...")
    optimizer = CVXPYTargetExposureOptimizer(
        initial_values=initial_values, W=W, F=F, price=price,
        tickers=tickers, factor_names=factor_names
    )

    print("\nInitial Exposures:")
    for i, factor in enumerate(factor_names):
        print(f"  {factor}: {optimizer.f_current[i]:.4f}")

    print("\n3. Running CVXPY optimization...")
    f_target = {"beta": 0.5} #, "size": -0.3}

    # CVXPY版の最適化を実行
    result = optimizer.optimize_portfolio(
        f_target=f_target,
        tolerance=0.5,  # 非ターゲット因子の許容変化
        long_only=True,
        x_bounds=(-5.0, 5.0),  # モデルPFへの投資比率の限界を少し広げる
    )

    print("\n4. Displaying results...")
    print(optimizer.get_portfolio_summary(result))

    return optimizer, result


if __name__ == "__main__":
    print("--- Running Original Scipy Optimizer ---")
    opt_scipy, res_scipy = run_optimization_example()

    if res_scipy.get('success'):
        print("\n\n--- Running CVXPY Optimizer ---")
        opt_cvx, res_cvx = run_optimization_example_cvxpy()

        if res_cvx.get('success'):
            print("\n\n=== Final Portfolio (Top 10 by Final Value) ===")
            portfolio_df = res_cvx['portfolio_df']
            print(portfolio_df.nlargest(10, 'final_value')[['ticker', 'final_value', 'shares']].to_string(index=False))

            print("\n=== Style Exposure Details ===")
            print(res_cvx['exposure_df'].to_string(index=False))