"""Submission policy over local knowledge; no simulation or truth access."""


class SubmissionPolicy:
    @staticmethod
    def reason(p, now, step_limit, wall_limit, elapsed_walltime,
               all_bombs, known_count, cell_count, recent_gain,
               elected, rendezvous_until):
        reserve = max(p.walltime_reserve, p.walltime_reserve_fraction * (wall_limit or 0))
        minimum = max(p.min_exploration_steps, p.min_exploration_fraction * (step_limit or 0))
        enough = known_count >= p.known_finish_fraction * cell_count
        stagnant = (recent_gain < p.low_gain_fraction * cell_count
                    and known_count >= p.stagnant_finish_fraction * cell_count)
        normal = now >= minimum and all_bombs and (enough or stagnant) and not rendezvous_until
        if wall_limit is not None and elapsed_walltime >= wall_limit - reserve:
            return 'walltime emergency reserve'
        if step_limit is not None and now >= p.emergency_step_fraction * step_limit:
            return 'timestep emergency fallback'
        if elected and step_limit is not None and now >= p.coordinated_step_fraction * step_limit:
            return 'coordinated timestep fallback'
        if elected and normal:
            return 'coverage threshold' if enough else 'low recent exploration gain'
        return None
