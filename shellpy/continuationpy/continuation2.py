from dataclasses import dataclass
import time
import warnings

import numpy as np
import scipy.linalg
import matplotlib.pyplot as plt
import scipy.sparse.linalg as spla


@dataclass(frozen=True)
class ContinuationOptions:
    """Optional performance controls for :class:`Continuation2`.

    Defaults reproduce full Newton continuation and a stability check at every
    accepted point. ``combined_evaluation`` uses ``model['evaluate']`` when it
    is available. ``bordered`` computes subsequent tangents from a square
    bordered system and falls back to QR automatically if that solve fails.
    """

    combined_evaluation: bool = True
    tangent_method: str = "qr"
    jacobian_update_interval: int = 1
    stability_check_interval: int = 1

    def __post_init__(self):
        if self.tangent_method not in {"qr", "bordered"}:
            raise ValueError("tangent_method must be 'qr' or 'bordered'")
        if self.jacobian_update_interval < 1:
            raise ValueError("jacobian_update_interval must be at least one")
        if self.stability_check_interval < 1:
            raise ValueError("stability_check_interval must be at least one")


class Continuation2:
    """Trace equilibrium paths with a scaled pseudo-arclength corrector.

    This implementation solves a square augmented Newton system and is the
    preferred continuation class for larger models. Real-time visualization
    is optional and configured with ``parameters['plot_real_time']``.
    """

    def __init__(self, model, options=None):
        self.model = model
        if options is None:
            options = ContinuationOptions()
        elif isinstance(options, dict):
            options = ContinuationOptions(**options)
        elif not isinstance(options, ContinuationOptions):
            raise TypeError("options must be ContinuationOptions, a dictionary, or None")
        self.options = options
        self.parameters = {
            'cont_max': 1000,
            'h_max': 2e-2,
            'h0': 1e-3,
            'h_min': 1e-6,
            'i_max': 6,
            'i_control': 3,
            'tol1': 1e-9,
            'tol2': 1e-9,
            'tol_rank': 1e-5,
            'index1': 0,
            'index2': -1,
            'jacobian_corrector': True,
            'min_param_component': 1e-3,
            'norm_load': 1.0,
            'determine_bifurcation': False,
            'determine_branch_point': False,
            'plot_real_time': False,
            'step_offset': 0,
        }

        self.branches = {}
        self._branch_lines = {}
        self.ref_load_norm = 1.0
        self.plotter = self.model.get('plotter')
        self.fig = (self.plotter.figure if self.plotter is not None
                    else self.model.get('figure'))
        self._last_gui_event_time = -np.inf

    def _process_gui_events(self, *, force=False):
        """Service an interactive plot between nonlinear solver operations."""
        if not self.parameters.get('plot_real_time', False):
            return
        now = time.monotonic()
        interval = max(float(self.model.get('gui_event_interval', 0.1)), 0.0)
        if not force and now - self._last_gui_event_time < interval:
            return
        self._last_gui_event_time = now

        if self.plotter is not None:
            process_events = getattr(self.plotter, 'process_events', None)
            if process_events is not None:
                process_events()
                return
        if self.fig is not None:
            try:
                self.fig.canvas.flush_events()
            except (NotImplementedError, RuntimeError):
                pass

    def evaluate(self, state, *, need_jacobian=True):
        """Evaluate equilibrium equations through the configured model API."""
        if (need_jacobian and self.options.combined_evaluation
                and self.model.get('evaluate') is not None):
            residue, jacobian = self.model['evaluate'](state, self.model)
            return np.asarray(residue), np.asarray(jacobian)
        residue = np.asarray(self.model['residue'](state, self.model))
        jacobian = None
        if need_jacobian:
            jacobian = np.asarray(self.model['jacobian'](state, self.model))
        return residue, jacobian

    def continue_branch(self, u0, t0, w0, branch_name=None):
        if branch_name is None:
            branch_name = "default"

        h = self.parameters['h0']
        w = w0
        u = u0.copy()
        t_u = t0
        self._process_gui_events(force=True)
        _, jacobian_u = self.evaluate(u)
        self._process_gui_events(force=True)
        stability_u, _ = self.model['stability_check'](u, jacobian_u, self.model)
        last_stability_state = u.copy()

        u_load = np.zeros(np.shape(u0))
        u_load[self.parameters["index2"]] = self.parameters.get("norm_load", 1.0)
        load = self.model['residue'](u_load, self.model)

        self.ref_load_norm = np.linalg.norm(load, np.inf)
        if self.ref_load_norm < 1e-12:
            self.ref_load_norm = 1.0

        print(f"Reference load norm: {self.ref_load_norm}")

        cont = int(self.parameters.get('step_offset', 0))
        while cont < self.parameters['cont_max']:
            self._process_gui_events()
            if h < self.parameters['h_min']:
                print("-------- Step size is below the minimum. Stopping. --------")
                break

            # Predictor step.
            v = u + h * w * t_u

            converged = False

            # Corrector: Newton iteration on the augmented system.
            for i in range(1, self.parameters['i_max'] + 1):
                self._process_gui_events()
                update_jacobian = (
                    i == 1 or (
                        self.parameters['jacobian_corrector']
                        and (i - 1) % self.options.jacobian_update_interval == 0
                    )
                )
                if update_jacobian:
                    residue, jacobian_v = self.evaluate(v)
                else:
                    residue, _ = self.evaluate(v, need_jacobian=False)

                # Pseudo-arclength constraint: (v - u)^T t_u = h w.
                g = np.dot(v - u, t_u) - (h * w)

                # Square augmented Jacobian.
                J_aug = np.vstack((jacobian_v, t_u))

                # Augmented residual vector.
                rhs = np.append(-residue, -g)

                # Scale each row to improve the conditioning of mixed units.
                scales = np.max(np.abs(J_aug), axis=1)

                scales[scales == 0] = 1.0

                J_cond = J_aug / scales[:, np.newaxis]
                rhs_cond = rhs / scales

                try:
                    dv = scipy.linalg.solve(J_cond, rhs_cond)
                except scipy.linalg.LinAlgError:
                    dv = np.linalg.lstsq(J_cond, rhs_cond, rcond=None)[0]

                v = v + dv
                self._process_gui_events()

                error1 = np.linalg.norm(residue, np.inf) / self.ref_load_norm
                error2 = np.linalg.norm(dv, np.inf) / (np.linalg.norm(v, np.inf) + 1e-12)

                if error1 < self.parameters['tol1'] and error2 < self.parameters['tol2']:
                    converged = True
                    break

            if not converged:
                h /= 2
                print(f"-------- Corrector failed at step {cont}. Reducing step to {h:e}. --------")
                continue

            cont += 1
            check_stability = cont % self.options.stability_check_interval == 0
            if check_stability:
                stability_v, _ = self.model['stability_check'](
                    v, jacobian_v, self.model
                )
                self._process_gui_events()
            else:
                stability_v = stability_u

            if stability_u * stability_v < 0:
                if self.parameters['determine_bifurcation']:
                    print("-------- Bifurcation detected. Locating the critical point. --------")
                    self.determining_bifurcation_point(
                        last_stability_state, v, branch_name
                    )
                else:
                    print("-------- Bifurcation detected; critical-point search is disabled. --------")

            if check_stability:
                last_stability_state = v.copy()

            t_v = self.tangent_vector(jacobian_v, reference=t_u)
            self._process_gui_events()

            if np.dot(t_u, t_v) < 0:
                if self.parameters['determine_branch_point']:
                    print("-------- Turning point detected. Locating the critical point. --------")
                    self.determining_branch_point(u, v, branch_name)
                else:
                    print("-------- Turning point detected; critical-point search is disabled. --------")
                w = -w

            u = v
            t_u = t_v
            jacobian_u = jacobian_v
            stability_u = stability_v

            print(
                f"n={cont}   i={i}  error1={error1:e}   error2={error2:e}   "
                f"h={h:e}  stability={stability_v:e}  type=PR")

            self.save_results(branch_name, u, t_u, stability_u, "PR", cont)
            h = self.step_size_adjustment(i, h)

            checkpoint = self.model.get('checkpoint_function')
            if checkpoint is not None:
                checkpoint(
                    state=u,
                    tangent=t_u,
                    direction=w,
                    next_step=h,
                    point_index=cont,
                    branch_name=branch_name,
                )

            if self.check_solution_boundary(u):
                print("-------- Solution boundary reached. Stopping continuation. --------")
                break

    def tangent_vector(self, jacobian, determine_f=False, reference=None):
        if (self.options.tangent_method == "bordered" and reference is not None
                and not determine_f):
            tangent = self._bordered_tangent(jacobian, reference)
            if tangent is not None:
                if jacobian.shape[1] == jacobian.shape[0] + 1:
                    tangent = self._ensure_parameter_progress(jacobian, tangent)
                return tangent

        n, m = jacobian.shape

        # The Jacobian has shape n x (n+1); its null vector is obtained by QR.
        Q, R = scipy.linalg.qr(jacobian.T, mode='full')

        # Use determinant signs to avoid overflow.
        sign_Q, _ = np.linalg.slogdet(Q)
        sign_R, _ = np.linalg.slogdet(R[:n, :])

        sign_f = sign_Q * sign_R
        t = sign_f * Q[:, -1]

        if m == n + 1:
            t = self._ensure_parameter_progress(jacobian, t)

        if determine_f:
            return t, sign_f
        else:
            return t

    @staticmethod
    def _bordered_tangent(jacobian, reference):
        """Return the oriented Jacobian null vector from a bordered solve."""
        bordered = np.vstack((jacobian, reference))
        right_hand_side = np.zeros(bordered.shape[0])
        right_hand_side[-1] = 1.0
        scales = np.max(np.abs(bordered), axis=1)
        scales[scales == 0] = 1.0
        bordered_scaled = bordered / scales[:, np.newaxis]
        right_hand_side_scaled = right_hand_side / scales
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", scipy.linalg.LinAlgWarning)
                tangent = scipy.linalg.solve(
                    bordered_scaled, right_hand_side_scaled
                )
        except (
            scipy.linalg.LinAlgError,
            scipy.linalg.LinAlgWarning,
            ValueError,
        ):
            return None
        norm = np.linalg.norm(tangent)
        if not np.isfinite(norm) or norm == 0:
            return None
        tangent /= norm
        if np.dot(tangent, reference) < 0:
            tangent = -tangent
        return tangent

    def determining_bifurcation_point(self, u_a, u_b, branch_name):
        """Approximate a bifurcation point by bisection."""
        u_l = u_a.copy()
        u_r = u_b.copy()
        tol = self.parameters.get('tol_rank', 1e-5)

        for _ in range(40):
            u_m = (u_l + u_r) / 2.0

            J_m = self.model['jacobian'](u_m, self.model)
            stab_m, _ = self.model['stability_check'](u_m, J_m, self.model)

            if np.linalg.norm(u_r - u_l) < tol:
                break

            J_a = self.model['jacobian'](u_l, self.model)
            stab_a, _ = self.model['stability_check'](u_l, J_a, self.model)

            if stab_a * stab_m < 0:
                u_r = u_m
            else:
                u_l = u_m

        # Save the final critical-point estimate.
        J_m = self.model['jacobian'](u_m, self.model)
        t_m = self.tangent_vector(J_m)
        stab_m, tipo_bif = self.model['stability_check'](u_m, J_m, self.model)
        self.save_results(branch_name, u_m, t_m, stab_m, tipo_bif or "BIF", -1)
        return u_m

    def determining_branch_point(self, u_a, u_b, branch_name):
        """Approximate a turning point by bisection."""
        u_l = u_a.copy()
        u_r = u_b.copy()
        tol = self.parameters.get('tol_rank', 1e-5)

        J_a = self.model['jacobian'](u_l, self.model)
        t_a = self.tangent_vector(J_a)

        for _ in range(40):
            u_m = (u_l + u_r) / 2.0

            J_m = self.model['jacobian'](u_m, self.model)
            t_m = self.tangent_vector(J_m)

            if np.linalg.norm(u_r - u_l) < tol:
                break

            if np.dot(t_a, t_m) < 0:
                u_r = u_m
            else:
                u_l = u_m

        # Save the final critical-point estimate.
        J_m = self.model['jacobian'](u_m, self.model)
        t_m = self.tangent_vector(J_m)
        stab_m, _ = self.model['stability_check'](u_m, J_m, self.model)
        self.save_results(branch_name, u_m, t_m, stab_m, "BPS", -1)
        return u_m

    def save_results(self, branch_name, u, t_u, stability_u, point_type, cont):
        if branch_name not in self.branches:
            self.branches[branch_name] = []

        result = {
            'u': u.copy(),
            't_u': t_u.copy(),
            'stability_check': stability_u,
            'point_type': point_type
        }
        self.branches[branch_name].append(result)

        # Output callbacks may also persist a state, so call them independently
        # of the real-time plotting option.
        if self.model.get("output_function") is not None:
            u1, u2, label1, label2 = self.model["output_function"](u)
        else:
            u1 = u[self.parameters['index1']]
            u2 = u[self.parameters['index2']]
            label1 = f"u{self.parameters['index1']}"
            label2 = f"u{self.parameters['index2']}"
        u1 = float(np.asarray(u1))
        u2 = float(np.asarray(u2))
        result['output'] = (u1, u2)

        if self.parameters.get('plot_real_time', False):
            if self.plotter is not None:
                self.plotter.update(
                    branch_name, u1, u2, state=u, point_type=point_type,
                    stability=stability_u, point_index=cont,
                )
                return
            # The option is commonly enabled after construction.  Always turn
            # interactive mode on here, including when the model supplied an
            # already prepared two-panel figure.
            plt.ion()
            if self.fig is None:
                self.fig = plt.figure(1)
                if not self.fig.axes:
                    self.fig.add_subplot(111)
            self.fig.show()

            marker = 'o' if point_type == "PR" else 's'
            if point_type == "PR" and self.model.get('regular_point_color'):
                color = self.model['regular_point_color']
            else:
                color = 'red' if stability_u > 0 else ('blue' if point_type == "PR" else 'black')
            size = 5
            label_text = '' if point_type == "PR" else point_type

            ax = self.model.get('diagram_axes')
            if ax is None or ax not in self.fig.axes:
                ax = self.fig.axes[0]

            if len(self.branches[branch_name]) == 1:
                ax.set_title('Bifurcation diagram')
                ax.grid(True)
                ax.set_xlabel(label1)
                ax.set_ylabel(label2)

            if label_text:
                ax.text(u1 + 0.02, u2 + 0.02, label_text, color='black', fontsize=10)

            line = self._branch_lines.get(branch_name)
            if line is None or line.axes is not ax:
                line, = ax.plot([], [], '-', linewidth=1.25,
                                color=self.model.get('branch_line_color'),
                                label=f'{branch_name} (computed)')
                self._branch_lines[branch_name] = line
                ax.legend()
            coordinates = [point['output'] for point in self.branches[branch_name]]
            line.set_data(*zip(*coordinates))
            ax.plot(u1, u2, marker, color=color, markersize=size)
            ax.relim()
            ax.autoscale_view()

            update_interval = max(1, int(self.model.get('plot_update_interval', 1)))
            if cont < 0 or cont % update_interval == 0:
                self.fig.canvas.draw()
                self.fig.canvas.flush_events()
                plt.pause(self.model.get('animation_pause', 0.001))

    def step_size_adjustment(self, i, h):
        factor = np.clip(np.sqrt(self.parameters['i_control'] / i), 0.5, 1.3)
        return float(np.clip(
            h * factor, self.parameters['h_min'], self.parameters['h_max']
        ))

    def check_solution_boundary(self, u):
        if 'boundary' in self.model:
            u_min = self.model['boundary'][:, 0]
            u_max = self.model['boundary'][:, 1]
            return bool(np.any(u < u_min) or np.any(u > u_max))
        return False

    def branch_switching_via_perturbation(self, u, J, num_tests=10):
        print("-------- Starting branch switching by perturbation. --------")
        n = self.model.get('n', len(u) - 1)
        Jx = J[:n, :n]

        try:
            eigenvalues, eigenvectors = spla.eigs(Jx, k=1, which='SM')
            min_idx = np.argmin(np.abs(eigenvalues))
            critical_mode = np.real(eigenvectors[:, min_idx])

            critical_mode = critical_mode / np.linalg.norm(critical_mode, np.inf)

            perturbation = np.zeros_like(u)
            epsilon = self.parameters['h0'] * 10
            perturbation[:n] = epsilon * critical_mode

            return u + perturbation

        except Exception as e:
            print(f"Perturbation failed: {e}")
            return u

    def _ensure_parameter_progress(self, jacobian, tangent):
        min_param_component = self.parameters.get('min_param_component', 1e-3)
        if abs(tangent[-1]) >= min_param_component:
            return tangent

        J_u = jacobian[:, :-1]
        J_p = jacobian[:, -1]
        try:
            du = scipy.linalg.lstsq(J_u, -J_p, cond=None)[0]
            tangent_alt = np.hstack((du, np.array([1.0])))

            tangent_alt_norm = np.linalg.norm(tangent_alt, np.inf)
            if tangent_alt_norm > 0:
                tangent_alt /= tangent_alt_norm
                if np.dot(tangent_alt, tangent) < 0:
                    tangent_alt = -tangent_alt
                return tangent_alt
        except Exception:
            pass

        return tangent
