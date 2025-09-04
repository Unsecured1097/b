import time  # 実行時間計測のために追加
import warnings
from typing import Dict, Union, Tuple, Optional, List

import cvxpy as cp
import numpy as np
import pandas as pd
from scipy.optimize import minimize


class BaseTargetExposureOptimizer:
    """
    ポートフォリオのファクターエクスポージャーを目標値に近づけるための
    最適化クラスの抽象ベースクラス。

    このクラスは、具体的な最適化手法（ソルバー）から独立した共通の
    初期化、データ検証、ヘルパー関数、結果のフォーマット機能を提供する。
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
        最適化器を初期化する。

        Parameters:
        -----------
        initial_values : pd.DataFrame or np.ndarray (N,)
            初期ポートフォリオの保有額（ウェイトではない）。
        W : np.ndarray (N, n_models)
            モデルポートフォリオ行列。各列が1つのモデルポートフォリオ。
        F : np.ndarray (N, K)
            資産ごとのファクターエクスポージャー行列。
        price : np.ndarray (N,)
            各資産の価格。
        tickers : List[str], optional
            資産のティッカーリスト。
        factor_names : List[str], optional
            F行列の列に対応するファクター名リスト。
        """
        self._process_and_validate_inputs(initial_values, W, F, price, tickers, factor_names)
        self.f_current = self._calculate_exposure(self.initial_values)

    def _process_and_validate_inputs(
            self, initial_values, W, F, price, tickers, factor_names
    ):
        """入力データを処理し、整合性を検証する。"""
        # --- 入力の前処理 ---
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

        self.factor_names = factor_names or [f"Factor_{i}" for i in range(self.K)]
        self.factor_map = {name: i for i, name in enumerate(self.factor_names)}

        # --- 次元のチェック ---
        if self.W.shape[0] != self.N:
            raise ValueError(f"Wの行数 ({self.W.shape[0]}) は資産数 N ({self.N}) と一致する必要があります。")
        if self.F.shape[0] != self.N:
            raise ValueError(f"Fの行数 ({self.F.shape[0]}) は資産数 N ({self.N}) と一致する必要があります。")
        if len(self.price) != self.N:
            raise ValueError(f"priceの長さ ({len(self.price)}) は資産数 N ({self.N}) と一致する必要があります。")
        if self.F.shape[1] != len(self.factor_names):
            raise ValueError(
                f"Fの列数 ({self.F.shape[1]}) はファクター数 K ({len(self.factor_names)}) と一致する必要があります。")

    def _calculate_gmv(self, portfolio_values: np.ndarray) -> float:
        """ポートフォリオのGMV (Gross Market Value) を計算する。"""
        return np.sum(np.abs(portfolio_values))

    def _calculate_exposure(self, portfolio_values: np.ndarray) -> np.ndarray:
        """ポートフォリオのファクターエクスポージャーを計算する。"""
        gmv = self._calculate_gmv(portfolio_values)
        if gmv == 0:
            return np.zeros(self.K)
        normalized_weights = portfolio_values / gmv
        return self.F.T @ normalized_weights

    def optimize_portfolio(self, *args, **kwargs) -> Dict:
        """
        ポートフォlio最適化を実行する。
        このメソッドはサブクラスで実装される必要がある。
        """
        raise NotImplementedError("このメソッドはサブクラスで実装する必要があります。")

    def _format_result(
            self,
            x_optimal: np.ndarray,
            v_final: np.ndarray,
            f_target: Dict[str, float],
            objective_value: float,
            success: bool,
            message: str,
            **kwargs
    ) -> Dict:
        """最適化結果を標準的な辞書形式に整形する。"""
        f_final = self._calculate_exposure(v_final)
        gmv_final = self._calculate_gmv(v_final)
        shares = np.divide(v_final, self.price, out=np.zeros_like(v_final), where=self.price != 0)

        result_dict = {
            'success': success,
            'message': message,
            'objective_value': objective_value,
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
        result_dict.update(kwargs)
        return result_dict

    def get_portfolio_summary(self, result: Dict) -> str:
        """最適化結果のサマリーを文字列として返す。"""
        if not result.get('success', False):
            return f"最適化に失敗しました: {result.get('message', 'メッセージなし')}"

        summary = [
            "=== ポートフォリオ最適化サマリー ===",
            f"成功: {result['success']}",
            f"メッセージ: {result['message']}",
            f"目的関数値: {result['objective_value']:.6f}",
            f"最終GMV: {result['gmv_final']:.4f}",
            "",
            "--- ファクターエクスポージャー比較 ---"
        ]

        exposure_df = result['exposure_df']
        for _, row in exposure_df.iterrows():
            factor, current, final, target = row['factor'], row['current_exposure'], row['final_exposure'], row[
                'target_exposure']
            if pd.isna(target):
                summary.append(f"{factor:>10}: {current:>8.4f} -> {final:>8.4f} (変化: {final - current:>+8.4f})")
            else:
                summary.append(
                    f"{factor:>10}: {current:>8.4f} -> {final:>8.4f} (目標: {target:>8.4f}, 差: {final - target:>+8.4f})")

        summary.append("\n--- ポートフォリオ金額変化 Top 10 ---")
        portfolio_df = result['portfolio_df'].copy()
        portfolio_df['value_change'] = portfolio_df['final_value'] - portfolio_df['original_value']
        top_changes = portfolio_df.reindex(portfolio_df['value_change'].abs().nlargest(10).index)

        for _, row in top_changes.iterrows():
            if abs(row['value_change']) > 1e-6:
                summary.append(
                    f"{row['ticker']:>10}: {row['shares']:>10.2f} 株 (金額変化: {row['value_change']:>+10.2f})")

        return "\n".join(summary)


class BarraTargetExposureOptimizer(BaseTargetExposureOptimizer):
    """
    scipy.optimize.minimize を使用してターゲットエクスポージャー最適化を行うクラス。
    """

    def _objective_function(self, x: np.ndarray, f_target: Dict[str, float]) -> float:
        """目的関数: 目標エクスポージャーとの二乗誤差を最小化する。"""
        v_final = self.initial_values + self.W @ x
        f_final = self._calculate_exposure(v_final)

        objective = 0.0
        for factor_name, target_value in f_target.items():
            factor_idx = self.factor_map.get(factor_name)
            if factor_idx is None:
                warnings.warn(f"目標ファクター '{factor_name}' はモデルに存在しません。無視します。")
                continue
            objective += (f_final[factor_idx] - target_value) ** 2
        return objective

    def _constraint_non_target_factors(self, x: np.ndarray, f_target: Dict[str, float], tolerance: float) -> np.ndarray:
        """制約: 非目標ファクターのエクスポージャーを許容範囲内に保つ。"""
        v_final = self.initial_values + self.W @ x
        f_final = self._calculate_exposure(v_final)
        non_target_indices = [i for i, name in enumerate(self.factor_names) if name not in f_target]
        if not non_target_indices:
            return np.array([])
        diff = f_final[non_target_indices] - self.f_current[non_target_indices]
        return tolerance - np.abs(diff)

    def _constraint_long_only(self, x: np.ndarray) -> np.ndarray:
        """制約: 最終的なポートフォリオの全てのポジションを非負にする。"""
        return self.initial_values + self.W @ x

    def optimize_portfolio(
            self,
            f_target: Dict[str, float],
            tolerance: float = 0.01,
            long_only: bool = True,
            x_bounds: Optional[Tuple[float, float]] = (-1.0, 1.0),
            method: str = 'SLSQP',
    ) -> Dict:
        """
        ポートフォリオ最適化を実行する。
        """
        x0 = np.zeros(self.n_models)
        bounds = [x_bounds] * self.n_models if x_bounds is not None else None

        constraints = []
        if tolerance is not None and tolerance > 0:
            constraints.append(
                {'type': 'ineq', 'fun': self._constraint_non_target_factors, 'args': (f_target, tolerance)})
        if long_only:
            constraints.append({'type': 'ineq', 'fun': self._constraint_long_only})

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
                warnings.warn(f"最適化が収束しませんでした: {result.message}")

            x_optimal = result.x
            v_final = self.initial_values + self.W @ x_optimal
            return self._format_result(
                x_optimal=x_optimal,
                v_final=v_final,
                f_target=f_target,
                objective_value=result.fun,
                success=result.success,
                message=result.message
            )
        except Exception as e:
            return {'success': False, 'message': f"最適化中にエラーが発生しました: {e}", 'error': e}


class CVXPYTargetExposureOptimizer(BaseTargetExposureOptimizer):
    """
    CVXPYを使用してターゲットエクスポージャー最適化を行うクラス。
    目的関数と制約から除算を排除し、数値安定性を向上させている。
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
        CVXPYを用いてポートフォリオ最適化を実行する。
        """
        x = cp.Variable(self.n_models)
        gmv_initial = self._calculate_gmv(self.initial_values)
        if gmv_initial == 0:
            return {'success': False, 'message': "初期GMVがゼロのため、最適化できません。"}

        v0, W_, F_ = cp.Constant(self.initial_values), cp.Constant(self.W), cp.Constant(self.F)
        v_final = v0 + W_ @ x
        f_final_unnormalized = F_.T @ v_final

        target_factor_names = [name for name in f_target if name in self.factor_map]
        if not target_factor_names:
            warnings.warn("モデル内に有効な目標ファクターが見つかりません。")
            return {'success': False, 'message': "有効な目標ファクターがありません。"}

        target_indices = [self.factor_map[name] for name in target_factor_names]
        target_values_unnormalized = gmv_initial * np.array([f_target[name] for name in target_factor_names])
        objective = cp.Minimize(cp.sum_squares(f_final_unnormalized[target_indices] - target_values_unnormalized))

        constraints = []
        if tolerance is not None and tolerance > 0:
            non_target_indices = [i for i, name in enumerate(self.factor_names) if name not in f_target]
            if non_target_indices:
                f_curr_unnormalized = F_.T @ v0
                delta_exposure_unnormalized = f_final_unnormalized[non_target_indices] - f_curr_unnormalized[
                    non_target_indices]
                constraints.append(cp.abs(delta_exposure_unnormalized) <= tolerance * gmv_initial)
        if long_only:
            constraints.append(v_final >= 0)
        if x_bounds:
            min_b, max_b = x_bounds
            if min_b is not None: constraints.append(x >= min_b)
            if max_b is not None: constraints.append(x <= max_b)

        try:
            problem = cp.Problem(objective, constraints)
            problem.solve(solver=solver, max_iter=max_iterations, eps_abs=solver_eps, eps_rel=solver_eps, polish=True,
                          verbose=False)

            success = problem.status in ["optimal", "optimal_inaccurate"]
            if not success:
                warnings.warn(f"最適化が失敗、または不正確な結果となりました: {problem.status}")

            x_optimal = x.value
            if x_optimal is None:
                return {'success': False,
                        'message': f"ソルバーが解を見つけられませんでした。ステータス: {problem.status}"}

            v_final_val = self.initial_values + self.W @ x_optimal
            return self._format_result(
                x_optimal=x_optimal,
                v_final=v_final_val,
                f_target=f_target,
                objective_value=problem.value,
                success=success,
                message=f"最適化成功 ({problem.status})。"
            )
        except Exception as e:
            return {'success': False, 'message': f"最適化中にエラーが発生しました: {e}", 'error': e}


class PADMWoodburyOptimizer(BaseTargetExposureOptimizer):
    """
    PADM (ADMMライク) + Woodburyの恒等式を用いて資産ウェイトを直接最適化するクラス。
    """

    def optimize_portfolio(
            self,
            f_target: Dict[str, float],
            tolerance: float = 0.01,
            long_only: bool = True,
            x_bounds: Optional[Tuple[float, float]] = (-1.0, 1.0),
            rho: float = 10.0,
            eta: float = 10.0,
            maxiter: int = 10000,
            tol: float = 1e-7,
            factor_cov: Optional[np.ndarray] = None,
            specific_risk: Optional[np.ndarray] = None,
    ) -> Dict:
        """
        PADMアルゴリズムで最適化を実行する。
        """
        n, k = self.N, self.K
        exposure_matrix = self.F
        v0 = self.initial_values.copy()
        ones = np.ones(n)

        factor_covariance = np.eye(k) if factor_cov is None else np.array(factor_cov)
        d = np.full(n, 1e-6) if specific_risk is None else np.array(specific_risk).flatten()

        if factor_covariance.shape != (k, k): raise ValueError("factor_covの次元が不正です。")
        if d.shape[0] != n: raise ValueError("specific_riskの長さが不正です。")
        if np.any(d <= 0):
            warnings.warn("specific_riskに非正の値が含まれるため、微小な正の値にクリップします。")
            d = np.clip(d, 1e-12, None)

        gmv0 = self._calculate_gmv(v0)
        if gmv0 == 0:
            return {'success': False, 'message': "初期GMVがゼロのため、最適化できません。"}

        valid_targets = {name: val for name, val in f_target.items() if name in self.factor_map}
        if not valid_targets:
            warnings.warn("モデル内に有効な目標ファクターが見つかりません。")
            return {'success': False, 'message': "有効な目標ファクターがありません。"}

        Tidx = np.array([self.factor_map[name] for name in valid_targets.keys()], dtype=int)
        t_unnorm = gmv0 * np.array([valid_targets[name] for name in valid_targets.keys()])

        v, y, u, s = v0.copy(), exposure_matrix.T @ v0, np.zeros(k), 0.0
        bar_y = exposure_matrix.T @ v0
        total_target = ones @ v0

        # Woodburyの恒等式のための事前計算
        B = factor_covariance + rho * np.eye(k)
        Binv = np.linalg.inv(B)
        Dinv = 1.0 / d
        XTDinvX = exposure_matrix.T @ (Dinv[:, None] * exposure_matrix)
        S_inv = np.linalg.inv(Binv + XTDinvX)

        def solve_v_update(rhs: np.ndarray) -> np.ndarray:
            """Woodburyの恒等式とSherman-Morrisonの公式を使って線形システムを解く。"""
            # (D + X B X^T)^{-1} rhs を計算
            temp = exposure_matrix.T @ (Dinv * rhs)
            part = S_inv @ temp
            M1_inv_rhs = Dinv * rhs - Dinv * (exposure_matrix @ part)

            # (M1 + eta 11^T)^{-1} M1_inv_rhs を計算
            z = Dinv * ones - Dinv * (
                    exposure_matrix @ (S_inv @ (exposure_matrix.T @ (Dinv * ones))))  # (D + X B X^T)^{-1} 1
            denom_rank1 = 1.0 + eta * (ones @ z)
            alpha = ones @ M1_inv_rhs
            return M1_inv_rhs - (eta * z) * (alpha / denom_rank1)

        it = 0
        for it in range(1, maxiter + 1):
            # vの更新
            rhs = rho * (exposure_matrix @ (y - u)) + eta * (total_target - s) * ones
            v = solve_v_update(rhs)

            # yの更新
            y_tilde = exposure_matrix.T @ v + u
            y_new = y_tilde.copy()
            y_new[Tidx] = t_unnorm
            non_mask = np.ones(k, dtype=bool)
            non_mask[Tidx] = False
            if non_mask.any():
                tol_money = tolerance * gmv0
                y_new[non_mask] = np.clip(y_tilde[non_mask], bar_y[non_mask] - tol_money, bar_y[non_mask] + tol_money)

            # 双対変数の更新
            u += exposure_matrix.T @ v - y_new
            s += ones @ v - total_target

            # 収束判定
            rp = np.linalg.norm(exposure_matrix.T @ v - y_new)
            rb = abs(ones @ v - total_target)
            rd = rho * np.linalg.norm(y_new - y)
            if rp < tol and rb < tol and rd < 1e-6: break
            y = y_new

        # 結果の整形
        delta = v - v0
        try:
            x_opt, _, _, _ = np.linalg.lstsq(self.W, delta, rcond=None)
        except Exception as e:
            return {'success': False, 'message': f"最小二乗法による射影に失敗しました: {e}", 'error': e}

        if x_bounds:
            x_opt = np.clip(x_opt, x_bounds[0] or -np.inf, x_bounds[1] or np.inf)

        v_final = v.copy()
        if long_only and np.any(v_final < -1e-12):
            warnings.warn("PADMの結果がロングオンリー制約に違反しています。")

        f_final_val = self._calculate_exposure(v_final)
        gmv_final_val = self._calculate_gmv(v_final)
        objective_val = np.sum((f_final_val[Tidx] - (t_unnorm / (gmv_final_val if gmv_final_val > 0 else gmv0))) ** 2)

        return self._format_result(
            x_optimal=x_opt,
            v_final=v_final,
            f_target=f_target,
            objective_value=float(objective_val),
            success=True,
            message=f"PADMは {it} 回の反復で収束しました。",
            padm_info={'iterations': it, 'rho': rho, 'eta': eta, 'residual_primal': float(rp),
                       'residual_budget': float(rb), 'residual_dual': float(rd)}
        )


# --- 実行例 ---
def create_sample_data() -> tuple:
    """デモ用のサンプルデータを生成する。"""
    np.random.seed(420)
    N, n_models, K = 1500, 5, 8
    tickers = [f"Stock_{i:02d}" for i in range(N)]
    initial_values = np.random.exponential(10000, N)
    W = np.random.normal(0, 1000, (N, n_models))
    F = np.random.normal(0, 1, (N, K))
    price = np.random.uniform(50, 200, N)
    factor_names = ['beta', 'momentum', 'quality', 'size', 'beta1', 'momentum1', 'quality1', 'size1']
    return initial_values, W, F, price, tickers, factor_names


def run_optimization_example(optimizer_class, **kwargs):
    """指定された最適化クラスで一連の最適化例を実行する。"""
    print(f"--- {optimizer_class.__name__} を実行中 ---")
    print("1. サンプルデータを生成中...")
    initial_values, W, F, price, tickers, factor_names = create_sample_data()

    print("2. 最適化器を初期化中...")
    optimizer = optimizer_class(
        initial_values=initial_values, W=W, F=F, price=price,
        tickers=tickers, factor_names=factor_names
    )

    print("\n初期エクスポージャー:")
    # optimizer.f_current と optimizer.factor_names を使ってSeriesを作成し表示
    initial_exposures = pd.Series(optimizer.f_current, index=optimizer.factor_names)
    print(initial_exposures.to_string())

    print("\n3. 最適化を実行中...")
    f_target = {"beta": 0.5, "size": -1}

    # --- 変更点: 実行時間を計測し、結果に含める ---
    start_time = time.time()
    result = optimizer.optimize_portfolio(f_target=f_target, **kwargs)
    end_time = time.time()
    elapsed_time = end_time - start_time
    print(f"最適化所要時間: {elapsed_time:.4f} 秒")
    # 結果辞書に実行時間を追加
    result['elapsed_time'] = elapsed_time
    # --------------------------

    print("\n4. 結果を表示中...")
    print(optimizer.get_portfolio_summary(result))
    return optimizer, result


if __name__ == "__main__":
    # --- 変更点: 逐次実行するようにif文を削除 ---

    # Scipy版
    opt_scipy, res_scipy = run_optimization_example(
        BarraTargetExposureOptimizer,
        tolerance=0.01,
        long_only=False
    )

    # CVXPY版
    print("\n\n")
    opt_cvx, res_cvx = run_optimization_example(
        CVXPYTargetExposureOptimizer,
        tolerance=0.01,
        long_only=False,
        x_bounds=(-5.0, 5.0)
    )

    # PADM版
    print("\n\n")
    opt_padm, res_padm = run_optimization_example(
        PADMWoodburyOptimizer,
        tolerance=0.01,
        long_only=False,
        x_bounds=(-5.0, 5.0)
    )

    # PADMの結果が成功した場合のみ、追加情報を表示
    if res_padm and res_padm.get('success'):
        print("\nPADM x_optimal (絶対値上位5):")
        x_abs_sorted = sorted(zip(range(len(res_padm['x_optimal'])), res_padm['x_optimal']),
                              key=lambda item: abs(item[1]), reverse=True)
        for i, val in x_abs_sorted[:5]:
            print(f"  model_{i}: {val:.6f}")
        # ----------------------------------------

        # 総合比較表の作成
        print("\n\n" + "=" * 20 + " 総合比較サマリー " + "=" * 20)

        results_list = [
            ("Scipy", res_scipy),
            ("CVXPY", res_cvx),
            ("PADM", res_padm)
        ]

        # 初期エクスポージャーと目標エクスポージャーを準備
        initial_exposures = pd.Series(opt_scipy.f_current, index=opt_scipy.factor_names)
        f_target = {"beta": 0.5, "size": -0.1}
        target_exposures = pd.Series(f_target)

        # 比較データを格納する辞書
        comparison_data = {
            'Initial': {
                'GMV': opt_scipy._calculate_gmv(opt_scipy.initial_values),
                'beta': initial_exposures.get('beta'),
                'size': initial_exposures.get('size'),
                'Objective Value': None,
                'Elapsed Time (s)': None
            },
            'Target': {
                'GMV': None,
                'beta': target_exposures.get('beta'),
                'size': target_exposures.get('size'),
                'Objective Value': None,
                'Elapsed Time (s)': None
            }
        }

        # 各オプティマイザの結果を追加
        for name, result in results_list:
            if result.get('success'):
                final_exposures = pd.Series(result['f_final'], index=result['exposure_df']['factor'])
                comparison_data[name] = {
                    'GMV': result['gmv_final'],
                    'beta': final_exposures.get('beta'),
                    'size': final_exposures.get('size'),
                    'Objective Value': result['objective_value'],
                    'Elapsed Time (s)': result['elapsed_time']
                }
            else:
                comparison_data[name] = {
                    'GMV': 'Failed',
                    'beta': 'Failed',
                    'size': 'Failed',
                    'Objective Value': 'Failed',
                    'Elapsed Time (s)': result.get('elapsed_time', 0)
                }

        # DataFrameを作成して表示
        summary_df = pd.DataFrame.from_dict(comparison_data, orient='index')

        formatters = {
            'Objective Value': lambda x: f"{x:,.6f}" if isinstance(x, (int, float)) else x,
            'GMV': lambda x: f"{x:,.2f}" if isinstance(x, (int, float)) else x,
            'Elapsed Time (s)': lambda x: f"{x:,.4f}" if isinstance(x, (int, float)) else x,
            'beta': lambda x: f"{x:,.4f}" if isinstance(x, (int, float)) else x,
            'size': lambda x: f"{x:,.4f}" if isinstance(x, (int, float)) else x,
        }
        print(summary_df.to_string(formatters=formatters))
        # --- ここまで ---
