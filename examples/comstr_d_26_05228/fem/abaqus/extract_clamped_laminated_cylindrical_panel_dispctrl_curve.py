from __future__ import print_function

from odbAccess import openOdb


ODB_PATH = "panel_c3d20_40x40x8_dispctrl_run.odb"
OUTPUT_PATH = "clamped_laminated_cylindrical_panel_c3d20_40x40x8_dispctrl.txt"
TARGET_NODE = "58098"


odb = openOdb(path=ODB_PATH, readOnly=True)
try:
    step = odb.steps["DISPLACEMENT_CONTROL"]
    candidates = []
    for region_name, region in step.historyRegions.items():
        if (
            TARGET_NODE in region_name
            and "U3" in region.historyOutputs
            and "RF3" in region.historyOutputs
        ):
            candidates.append(
                (
                    region_name,
                    region.historyOutputs["U3"].data,
                    region.historyOutputs["RF3"].data,
                )
            )

    if len(candidates) != 1:
        raise RuntimeError(
            "Expected one U3/RF3 history for node %s; found %s"
            % (TARGET_NODE, [item[0] for item in candidates])
        )

    region_name, displacement_history, reaction_history = candidates[0]
    if len(displacement_history) != len(reaction_history):
        raise RuntimeError("U3 and RF3 histories have different lengths")

    curve = []
    for displacement_pair, reaction_pair in zip(
            displacement_history, reaction_history):
        time_u3, u3 = displacement_pair
        time_rf3, rf3 = reaction_pair
        if abs(time_u3 - time_rf3) > 1.0e-10:
            raise RuntimeError("U3 and RF3 histories are not aligned")
        curve.append((-u3, -rf3))

    with open(OUTPUT_PATH, "w") as output:
        output.write("# displacement_uz load_P\n")
        output.write(
            "# source: %s, %s, U3/RF3 at %s\n"
            % (ODB_PATH, step.name, region_name)
        )
        for displacement, load in curve:
            output.write("%.12g %.12g\n" % (displacement, load))

    print("Extracted %d points to %s" % (len(curve), OUTPUT_PATH))
finally:
    odb.close()
