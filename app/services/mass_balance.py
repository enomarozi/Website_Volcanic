import math

class MassBalanceService:
    def __init__(self, relative_tolerance=1e-6, absolute_tolerance=1e-12):
        self.relative_tolerance = float(relative_tolerance)
        self.absolute_tolerance = float(absolute_tolerance)

    def validate(self, source_mass, deposited_mass, airborne_mass, grid_deposited_mass=None):
        values = [source_mass, deposited_mass, airborne_mass]
        if grid_deposited_mass is not None:
            values.append(grid_deposited_mass)
        values = [float(v) for v in values]
        if not all(math.isfinite(v) and v >= 0 for v in values):
            raise ValueError("Mass values must be finite and non-negative.")
        source_mass, deposited_mass, airborne_mass = values[:3]
        if self.relative_tolerance < 0 or self.absolute_tolerance < 0:
            raise ValueError("Mass tolerances must be non-negative.")

        simulated_mass = deposited_mass + airborne_mass
        error = source_mass - simulated_mass
        tolerance = max(self.absolute_tolerance, source_mass * self.relative_tolerance)
        valid = abs(error) <= tolerance
        grid_error = grid_valid = None

        if grid_deposited_mass is not None:
            grid_deposited_mass = values[3]
            grid_error = deposited_mass - grid_deposited_mass
            grid_valid = abs(grid_error) <= tolerance

        return {
            "source_mass": source_mass,
            "deposited_mass": deposited_mass,
            "airborne_mass": airborne_mass,
            "simulated_mass": simulated_mass,
            "error": error,
            "relative_error": abs(error) / max(source_mass, self.absolute_tolerance),
            "tolerance": tolerance,
            "valid": valid,
            "grid_deposited_mass": grid_deposited_mass,
            "grid_mass_error": grid_error,
            "grid_valid": grid_valid,
            "valid_all": bool(valid and (grid_valid is None or grid_valid))
        }
