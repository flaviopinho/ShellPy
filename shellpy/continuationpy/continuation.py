import numpy as np
import matplotlib.pyplot as plt
import scipy


class Continuation:
    """Trace nonlinear equilibrium paths with predictor-corrector continuation.

    The model dictionary must provide ``residue``, ``jacobian``,
    ``stability_check``, and ``boundary`` callables/data. An optional
    ``output_function`` maps a state to two plotted quantities and labels;
    an optional ``plotter`` accepts a :class:`NonlinearAnalysisPlotter`.
    """

    def __init__(self, model):
        self.model = model
        self.parameters = {

            'cont_max': 1000,  # Maximum number of continuation steps
            'h_max': 2e-2,  # Maximum step size
            'h0': 1e-3,  # Initial step size
            'h_min': 1e-6,  # Minimum step size
            'i_max': 6,  # Maximum corrector iterations
            'i_control': 3,
            'tol1': 1e-9,  # Residual tolerance
            'tol2': 1e-9,  # Correction tolerance
            'tol_rank': 1e-5,
            'index1': 0,
            'index2': -1,
            'jacobian_corrector': True,
            'solver_pinv': True,
            # Prevent a nearly zero load-parameter component in the tangent.
            'min_param_component': 1e-3,
        }

        self.branches = {}
        self._branch_lines = {}
        self.plotter = self.model.get('plotter')

        # Reuse a figure prepared by an interactive example when provided.
        self.fig = (self.plotter.figure if self.plotter is not None
                    else self.model.get('figure'))
        if self.fig is None:
            self.fig = plt.figure(1)
            if not self.fig.axes:
                self.fig.add_subplot(111)

    def evaluate(self, state, *, need_jacobian=True):
        """Evaluate the residual and optional Jacobian, jointly when available."""
        if need_jacobian and self.model.get('evaluate') is not None:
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
        u = u0
        t_u = t0
        _, jacobian_u = self.evaluate(u)
        stability_u, _ = self.model['stability_check'](u, jacobian_u, self.model)

        for cont in range(self.parameters['cont_max']):
            if h < self.parameters['h_min']:
                print("-------- Step size is below the minimum. --------")
                break

            # Predictor
            v = u + h * w * t_u

            converged = False
            for i in range(1, self.parameters['i_max'] + 1):
                # Corrector
                if self.parameters['jacobian_corrector']:
                    residue, jacobian_v = self.evaluate(v)
                else:
                    residue, _ = self.evaluate(v, need_jacobian=False)
                    jacobian_v = jacobian_u

                if self.parameters['solver_pinv']:
                    dv = np.linalg.pinv(jacobian_v) @ residue
                else:
                    dv = np.linalg.lstsq(jacobian_v, residue, rcond=None)[0]

                v = v - dv

                error1 = np.linalg.norm(residue, 2)
                error2 = np.linalg.norm(dv, 2) / (
                    np.linalg.norm(v, 2) + np.finfo(float).eps
                )

                if error1 < self.parameters['tol1'] or error2 < self.parameters['tol2']:
                    converged = True
                    break

            if not converged:
                h /= 2
                print("-------- Corrector did not converge. Reducing step size. --------")
                continue

            # Detect bifurcations.
            stability_v, _ = self.model['stability_check'](v, jacobian_v, self.model)

            if stability_u * stability_v < 0:
                print("-------- Bifurcation detected. --------")
                self.determining_bifurcation_point(u, v, branch_name)

            # Detect turning points.
            t_v = self.tangent_vector(jacobian_v)

            if np.dot(t_u, t_v) < 0:
                print("-------- Turning point detected. --------")
                self.determining_branch_point(u, v, branch_name)
                w = -w

            # Advance to the accepted point.
            u = v
            t_u = t_v
            jacobian_u = jacobian_v
            stability_u = stability_v

            self.model['u'] = u

            print(
                f"n={cont}   i={i}  error1={error1:e}   error2={error2:e}   "
                f"h={h:e}  stability={stability_v:e}  type=PR")

            self.save_results(branch_name, u, t_u, stability_u, "PR")

            h = self.step_size_adjustment(i, h)

            if self.check_solution_boundary(u):
                break

    def tangent_vector(self, jacobian, determine_f=False):
        n, m = jacobian.shape

        Q, R = np.linalg.qr(jacobian.T, mode='complete')
        det_Q = np.linalg.det(Q)
        det_R = np.linalg.det(R[:n, :])
        f = det_Q * det_R
        t = np.sign(f) * Q[:, -1]

        if m == n + 1:
            t = self._ensure_parameter_progress(jacobian, t)

        if determine_f:
            return t, f
        else:
            return t

    def determining_bifurcation_point(self, u1, u2, branch_name):
        jacobian_u1 = self.model['jacobian'](u1, self.model)
        jacobian_u2 = self.model['jacobian'](u2, self.model)

        stability_u1, type1 = self.model['stability_check'](u1, jacobian_u1, self.model)
        stability_u2, type2 = self.model['stability_check'](u2, jacobian_u2, self.model)

        if stability_u1 > 0:
            point_type = type1
            stability_um = stability_u1
            um = u1
        else:
            point_type = type2
            stability_um = stability_u2
            um = u2

        u10 = u1
        u20 = u2
        stability_10 = stability_u1
        stability_20 = stability_u2

        try:
            for j in range(10):
                fac = stability_u1 / (stability_u2 - stability_u1)
                if abs(fac) > 1:
                    fac = np.sign(fac) * 0.5

                um = u1 - fac * (u2 - u1)

                for i in range(1, self.parameters['i_max'] + 1):
                    # Corrector
                    residue = self.model['residue'](um)
                    jacobian_um = self.model['jacobian'](um)
                    dum = np.linalg.pinv(jacobian_um) @ residue

                    um = um - dum

                    error1 = np.linalg.norm(residue, 2)
                    error2 = np.linalg.norm(dum, 2) / (
                        np.linalg.norm(um, 2) + np.finfo(float).eps
                    )

                    if error1 < self.parameters['tol1'] or error2 < self.parameters['tol2']:
                        break

                stability_um, _ = self.model['stability_check'](um, jacobian_um, self.model)

                if abs(stability_um) < self.parameters['tol1']:
                    break

                if stability_u1 * stability_um < 0:
                    u2 = um
                    stability_u2 = stability_um
                elif stability_u2 * stability_um < 0:
                    u1 = um
                    stability_u1 = stability_um
        except Exception:
            fac = stability_10 / (stability_20 - stability_10)
            um = u10 - fac * (u20 - u10)
            jacobian_um = self.model['jacobian'](um)

        tm = self.tangent_vector(jacobian_um)
        self.save_results(branch_name, um, tm, stability_um, point_type)

    def determining_branch_point(self, u, v, branch_name):
        u1 = u
        u2 = v

        J1 = self.model['jacobian'](u1)
        J2 = self.model['jacobian'](u2)

        t1, f_1 = self.tangent_vector(J1, True)
        t2, f_2 = self.tangent_vector(J2, True)

        u10 = u1
        u20 = u2
        f_10 = f_1
        f_20 = f_2

        try:
            for j in range(10):
                fac = f_1 / (f_2 - f_1)
                if abs(fac) > 0.8:
                    fac = np.sign(fac) * 0.5

                um = u1 - fac * (u2 - u1)

                for i in range(1, self.parameters['i_max'] + 1):
                    # Corrector
                    H = self.model['residue'](um)
                    J_um = self.model['jacobian'](um)
                    dum = np.linalg.pinv(J_um) @ H
                    um -= dum

                    error1 = np.linalg.norm(H, 2)
                    error2 = np.linalg.norm(dum, 2) / (
                        np.linalg.norm(um, 2) + np.finfo(float).eps
                    )

                    if error1 < self.parameters['tol1'] or error2 < self.parameters['tol2']:
                        break

                _, f_m = self.tangent_vector(J_um, True)

                if abs(f_m) < self.parameters['tol1']:
                    break

                if f_1 * f_m < 0:
                    u2 = um
                    f_2 = f_m
                elif f_2 * f_m < 0:
                    u1 = um
                    f_1 = f_m

        except Exception:
            fac = f_10 / (f_20 - f_10)
            um = u10 - fac * (u20 - u10)
            J_um = self.model['jacobian'](um)

        try:
            rank_J_um = np.linalg.matrix_rank(J_um, tol=self.parameters['tol_rank'])
            stability_um = self.model['stability_check'](um, J_um, self.model)[0]
            if J_um.shape[1] - rank_J_um == 2:
                point_type = 'BPS'  # Simple branch point
            else:
                point_type = 'BPC'  # Complex branch point
        except Exception:
            point_type = 'BPC'
            stability_um = 0

        self.save_results(branch_name, um, t1, stability_um, point_type)

    def save_results(self, branch_name, u, t_u, stability_u, point_type):
        if branch_name not in self.branches:
            self.branches[branch_name] = []

        result = {
            'u': u,
            't_u': t_u,
            'stability_check': stability_u,
            'point_type': point_type
        }
        self.branches[branch_name].append(result)

        if self.model.get("output_function") is not None:
            u1, u2, label1, label2 = self.model["output_function"](u)
        else:
            u1 = u[self.parameters['index1']]
            u2 = u[self.parameters['index2']]
            label1 = f'u{self.parameters['index1']}'
            label2 = f'u{self.parameters['index2']}'

        # Store the plotted coordinates so the complete computed branch can be
        # updated as one continuous line instead of a collection of tiny points.
        result['output'] = (float(np.asarray(u1)), float(np.asarray(u2)))

        if self.plotter is not None:
            self.plotter.update(
                branch_name, u1, u2, state=u, point_type=point_type,
                stability=stability_u,
            )
            return

        if point_type == "PR":
            marker = 'o'
            if stability_u > 0:
                color = 'red'
            else:
                color = 'blue'
            label = ''
            size = 5
        else:
            marker = 's'
            color = 'black'
            label = point_type
            size = 5

        ax = self.model.get('diagram_axes')
        if ax is None or ax not in self.fig.axes:
            ax = self.fig.axes[0]
        ax.set_title('Bifurcation diagram')
        ax.grid(True)

        if label:
            ax.text(u1 + 0.02, u2 + 0.02, label, color='black', fontsize=10)

        ax.set_xlabel(label1)
        ax.set_ylabel(label2)

        line = self._branch_lines.get(branch_name)
        if line is None or line.axes is not ax:
            line_color = f'C{len(self._branch_lines) % 10}'
            line, = ax.plot([], [], '-', color=line_color, linewidth=1.25,
                            label=f'{branch_name} (computed)')
            self._branch_lines[branch_name] = line
            ax.legend()

        coordinates = [point['output'] for point in self.branches[branch_name]
                       if 'output' in point]
        line.set_data(*zip(*coordinates))
        ax.relim()
        ax.autoscale_view()

        ax.plot(u1, u2, marker, color=color, markersize=size)

        # Draw the complete frame synchronously. Some GUI backends, including
        # those selected by PyCharm, do not repaint during a numerical loop
        # when only draw_idle/flush_events are used.
        self.fig.canvas.draw()
        self.fig.canvas.flush_events()
        plt.pause(self.model.get('animation_pause', 0.001))

    def step_size_adjustment(self, i, h):
        factor = np.clip(np.sqrt(self.parameters['i_control'] / i), 0.5, 1.3)
        return float(np.clip(
            h * factor, self.parameters['h_min'], self.parameters['h_max']
        ))

    def check_solution_boundary(self, u):
        u_min = self.model['boundary'][:, 0]
        u_max = self.model['boundary'][:, 1]
        return bool(np.any(u < u_min) or np.any(u > u_max))

    def branch_switching(self, u, tol=None):

        J = self.model['jacobian'](u)

        if tol is None:
            tol = self.parameters['tol_rank']

        M = scipy.linalg.null_space(J, rcond=tol)  # Using scipy's null_space function

        if M.shape[1] == 2:
            t1, t2 = M[:, 0], M[:, 1]
            return t1, t2
        else:
            return self.branch_switching_via_perturbation(u)

    def branch_switching_via_perturbation(self, u, tol=None, num_tests=10):
        pass

    def _ensure_parameter_progress(self, jacobian, tangent):
        # Reconstruct an equivalent tangent with t_p = 1 when the current
        # tangent makes almost no progress in the load parameter.
        min_param_component = self.parameters.get('min_param_component', 1e-3)
        if abs(tangent[-1]) >= min_param_component:
            return tangent

        J_u = jacobian[:, :-1]
        J_p = jacobian[:, -1]
        try:
            du = np.linalg.lstsq(J_u, -J_p, rcond=None)[0]
            tangent_alt = np.hstack((du, np.array([1.0])))
            tangent_alt_norm = np.linalg.norm(tangent_alt, 2)
            if tangent_alt_norm > 0:
                tangent_alt /= tangent_alt_norm
                if np.dot(tangent_alt, tangent) < 0:
                    tangent_alt = -tangent_alt
                return tangent_alt
        except Exception:
            pass

        return tangent
