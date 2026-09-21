"""Named boundary-condition presets used by the historical examples.

Each field maps xi1 and xi2 to a pair of endpoint conditions. These dictionaries
preserve the existing numerical definitions, including legacy spellings.
F, S and C are basis-specific codes; similarly named presets from different
theories must not be treated as interchangeable. Copy a preset before editing.
"""

fully_clamped = {"u1": {"xi1": ("S", "S"),
                        "xi2": ("S", "S")},
                 "u2": {"xi1": ("S", "S"),
                        "xi2": ("S", "S")},
                 "u3": {"xi1": ("C", "C"),
                        "xi2": ("C", "C")}}


pinned = {"u1": {"xi1": ("S", "S"),
                 "xi2": ("S", "S")},
          "u2": {"xi1": ("S", "S"),
                 "xi2": ("S", "S")},
          "u3": {"xi1": ("S", "S"),
                 "xi2": ("S", "S")}}


simply_supported = {"u1": {"xi1": ("F", "F"),
                           "xi2": ("S", "S")},
                    "u2": {"xi1": ("S", "S"),
                           "xi2": ("F", "F")},
                    "u3": {"xi1": ("S", "S"),
                           "xi2": ("S", "S")}}


simply_supported_fsdt6 = {"u1": {"xi1": ("F", "F"),
                                 "xi2": ("S", "S")},
                          "u2": {"xi1": ("S", "S"),
                                 "xi2": ("F", "F")},
                          "u3": {"xi1": ("S", "S"),
                                 "xi2": ("S", "S")},
                          "v1": {"xi1": ("F", "F"),
                                 "xi2": ("F", "F")},
                          "v2": {"xi1": ("F", "F"),
                                 "xi2": ("F", "F")},
                          "v3": {"xi1": ("F", "F"),
                                 "xi2": ("F", "F")}}


fully_campled_fsdt6 = {"u1": {"xi1": ("S", "S"),
                              "xi2": ("S", "S")},
                       "u2": {"xi1": ("S", "S"),
                              "xi2": ("S", "S")},
                       "u3": {"xi1": ("C", "C"),
                              "xi2": ("C", "C")},
                       "v1": {"xi1": ("S", "S"),
                              "xi2": ("S", "S")},
                       "v2": {"xi1": ("S", "S"),
                              "xi2": ("S", "S")},
                       "v3": {"xi1": ("S", "S"),
                              "xi2": ("S", "S")}}


simply_supported_fsdt5 = {"u1": {"xi1": ("F", "F"),
                                 "xi2": ("S", "S")},
                          "u2": {"xi1": ("S", "S"),
                                 "xi2": ("F", "F")},
                          "u3": {"xi1": ("S", "S"),
                                 "xi2": ("S", "S")},
                          "v1": {"xi1": ("F", "F"),
                                 "xi2": ("F", "F")},
                          "v2": {"xi1": ("F", "F"),
                                 "xi2": ("F", "F")},
                          "v3": {"xi1": ("F", "F"),
                                 "xi2": ("F", "F")}}


fully_campled_fsdt5 = {"u1": {"xi1": ("S", "S"),
                              "xi2": ("S", "S")},
                       "u2": {"xi1": ("S", "S"),
                              "xi2": ("S", "S")},
                       "u3": {"xi1": ("C", "C"),
                              "xi2": ("C", "C")},
                       "v1": {"xi1": ("S", "S"),
                              "xi2": ("S", "S")},
                       "v2": {"xi1": ("S", "S"),
                              "xi2": ("S", "S")},
                       "v3": {"xi1": ("S", "S"),
                              "xi2": ("S", "S")}}


CCSS_fsdt6 = {"u1": {"xi1": ("S", "S"), "xi2": ("S", "S")},
              "u2": {"xi1": ("S", "S"), "xi2": ("F", "F")},
              "u3": {"xi1": ("C", "C"), "xi2": ("S", "S")},
              "v1": {"xi1": ("S", "S"), "xi2": ("F", "F")},
              "v2": {"xi1": ("S", "S"), "xi2": ("F", "F")},
              "v3": {"xi1": ("S", "S"), "xi2": ("F", "F")}}


SSCC_fsdt6 = {"u1": {"xi1": ("F", "F"), "xi2": ("S", "S")},
              "u2": {"xi1": ("S", "S"), "xi2": ("S", "S")},
              "u3": {"xi1": ("S", "S"), "xi2": ("C", "C")},
              "v1": {"xi1": ("F", "F"), "xi2": ("S", "S")},
              "v2": {"xi1": ("F", "F"), "xi2": ("S", "S")},
              "v3": {"xi1": ("F", "F"), "xi2": ("S", "S")}}


CSCS_fsdt6 = {"u1": {"xi1": ("S", "F"), "xi2": ("S", "S")},
              "u2": {"xi1": ("S", "S"), "xi2": ("S", "F")},
              "u3": {"xi1": ("C", "S"), "xi2": ("C", "S")},
              "v1": {"xi1": ("S", "F"), "xi2": ("S", "F")},
              "v2": {"xi1": ("S", "F"), "xi2": ("S", "F")},
              "v3": {"xi1": ("S", "F"), "xi2": ("S", "F")}}


SCSC_fsdt6 = {"u1": {"xi1": ("F", "S"), "xi2": ("S", "S")},
              "u2": {"xi1": ("S", "S"), "xi2": ("F", "S")},
              "u3": {"xi1": ("S", "C"), "xi2": ("S", "C")},
              "v1": {"xi1": ("F", "S"), "xi2": ("F", "S")},
              "v2": {"xi1": ("F", "S"), "xi2": ("F", "S")},
              "v3": {"xi1": ("F", "S"), "xi2": ("F", "S")}}


CCCC_fsdt6 = {"u1": {"xi1": ("S", "S"), "xi2": ("S", "S")},
              "u2": {"xi1": ("S", "S"), "xi2": ("S", "S")},
              "u3": {"xi1": ("C", "C"), "xi2": ("C", "C")},
              "v1": {"xi1": ("S", "S"), "xi2": ("S", "S")},
              "v2": {"xi1": ("S", "S"), "xi2": ("S", "S")},
              "v3": {"xi1": ("S", "S"), "xi2": ("S", "S")}}


SSSS_fsdt6 = {"u1": {"xi1": ("F", "F"), "xi2": ("S", "S")},
              "u2": {"xi1": ("S", "S"), "xi2": ("F", "F")},
              "u3": {"xi1": ("S", "S"), "xi2": ("S", "S")},
              "v1": {"xi1": ("F", "F"), "xi2": ("F", "F")},
              "v2": {"xi1": ("F", "F"), "xi2": ("F", "F")},
              "v3": {"xi1": ("F", "F"), "xi2": ("F", "F")}}


CCFF_fsdt6 = {"u1": {"xi1": ("S", "S"), "xi2": ("F", "F")},
              "u2": {"xi1": ("S", "S"), "xi2": ("F", "F")},
              "u3": {"xi1": ("C", "C"), "xi2": ("F", "F")},
              "v1": {"xi1": ("S", "S"), "xi2": ("F", "F")},
              "v2": {"xi1": ("S", "S"), "xi2": ("F", "F")},
              "v3": {"xi1": ("S", "S"), "xi2": ("F", "F")}}


FFCC_fsdt6 = {"u1": {"xi1": ("F", "F"), "xi2": ("S", "S")},
              "u2": {"xi1": ("F", "F"), "xi2": ("S", "S")},
              "u3": {"xi1": ("F", "F"), "xi2": ("C", "C")},
              "v1": {"xi1": ("F", "F"), "xi2": ("S", "S")},
              "v2": {"xi1": ("F", "F"), "xi2": ("S", "S")},
              "v3": {"xi1": ("F", "F"), "xi2": ("S", "S")}}


CFCF_fsdt6 = {"u1": {"xi1": ("S", "F"), "xi2": ("S", "F")},
              "u2": {"xi1": ("S", "F"), "xi2": ("S", "F")},
              "u3": {"xi1": ("C", "F"), "xi2": ("C", "F")},
              "v1": {"xi1": ("S", "F"), "xi2": ("S", "F")},
              "v2": {"xi1": ("S", "F"), "xi2": ("S", "F")},
              "v3": {"xi1": ("S", "F"), "xi2": ("S", "F")}}


FCFC_fsdt6 = {"u1": {"xi1": ("F", "S"), "xi2": ("F", "S")},
              "u2": {"xi1": ("F", "S"), "xi2": ("F", "S")},
              "u3": {"xi1": ("F", "C"), "xi2": ("F", "C")},
              "v1": {"xi1": ("F", "S"), "xi2": ("F", "S")},
              "v2": {"xi1": ("F", "S"), "xi2": ("F", "S")},
              "v3": {"xi1": ("F", "S"), "xi2": ("F", "S")}}


SSSS = {"u1": {"xi1": ("F", "F"),
               "xi2": ("S", "S")},
        "u2": {"xi1": ("S", "S"),
               "xi2": ("F", "F")},
        "u3": {"xi1": ("S", "S"),
               "xi2": ("S", "S")}}


CCCC = {"u1": {"xi1": ("C", "C"),
               "xi2": ("C", "C")},
        "u2": {"xi1": ("C", "C"),
               "xi2": ("C", "C")},
        "u3": {"xi1": ("C", "C"),
               "xi2": ("C", "C")}}


SSCC = {"u1": {"xi1": ("F", "F"),
               "xi2": ("C", "C")},
        "u2": {"xi1": ("S", "S"),
               "xi2": ("C", "C")},
        "u3": {"xi1": ("S", "S"),
               "xi2": ("C", "C")}}


CCSS = {"u1": {"xi1": ("C", "C"),
               "xi2": ("S", "S")},
        "u2": {"xi1": ("C", "C"),
               "xi2": ("F", "F")},
        "u3": {"xi1": ("C", "C"),
               "xi2": ("S", "S")}}


SCCC = {"u1": {"xi1": ("F", "C"),
               "xi2": ("C", "C")},
        "u2": {"xi1": ("S", "C"),
               "xi2": ("C", "C")},
        "u3": {"xi1": ("S", "C"),
               "xi2": ("C", "C")}}


CSSS = {"u1": {"xi1": ("C", "F"),
               "xi2": ("S", "S")},
        "u2": {"xi1": ("C", "S"),
               "xi2": ("F", "F")},
        "u3": {"xi1": ("C", "S"),
               "xi2": ("S", "S")}}


SCSC = {"u1": {"xi1": ("F", "C"),
               "xi2": ("C", "S")},
        "u2": {"xi1": ("S", "C"),
               "xi2": ("C", "F")},
        "u3": {"xi1": ("S", "C"),
               "xi2": ("C", "S")}}


CSCS = {"u1": {"xi1": ("C", "F"),
               "xi2": ("S", "C")},
        "u2": {"xi1": ("C", "S"),
               "xi2": ("F", "C")},
        "u3": {"xi1": ("C", "S"),
               "xi2": ("S", "C")}}


SSFF = {"u1": {"xi1": ("F", "F"),
               "xi2": ("F", "F")},
        "u2": {"xi1": ("S", "S"),
               "xi2": ("F", "F")},
        "u3": {"xi1": ("S", "S"),
               "xi2": ("F", "F")}}


FFSS = {"u1": {"xi1": ("F", "F"),
               "xi2": ("S", "S")},
        "u2": {"xi1": ("F", "F"),
               "xi2": ("F", "F")},
        "u3": {"xi1": ("F", "F"),
               "xi2": ("S", "S")}}


CCFS = {"u1": {"xi1": ("C", "C"),
               "xi2": ("F", "S")},
        "u2": {"xi1": ("C", "C"),
               "xi2": ("F", "F")},
        "u3": {"xi1": ("C", "C"),
               "xi2": ("F", "S")}}


CFCF = {"u1": {"xi1": ("C", "F"),
               "xi2": ("C", "F")},
        "u2": {"xi1": ("C", "F"),
               "xi2": ("C", "F")},
        "u3": {"xi1": ("C", "F"),
               "xi2": ("C", "F")}}


CCFF = {"u1": {"xi1": ("C", "C"),
               "xi2": ("F", "F")},
        "u2": {"xi1": ("C", "C"),
               "xi2": ("F", "F")},
        "u3": {"xi1": ("C", "C"),
               "xi2": ("F", "F")}}


FFCC = {"u1": {"xi1": ("F", "F"),
               "xi2": ("C", "C")},
        "u2": {"xi1": ("F", "F"),
               "xi2": ("C", "C")},
        "u3": {"xi1": ("F", "F"),
               "xi2": ("C", "C")}}


FCFC = {"u1": {"xi1": ("F", "C"),
               "xi2": ("F", "C")},
        "u2": {"xi1": ("F", "C"),
               "xi2": ("F", "C")},
        "u3": {"xi1": ("F", "C"),
               "xi2": ("F", "C")}}


__all__ = ['fully_clamped', 'pinned', 'simply_supported', 'simply_supported_fsdt6', 'fully_campled_fsdt6', 'simply_supported_fsdt5', 'fully_campled_fsdt5', 'CCSS_fsdt6', 'SSCC_fsdt6', 'CSCS_fsdt6', 'SCSC_fsdt6', 'CCCC_fsdt6', 'SSSS_fsdt6', 'CCFF_fsdt6', 'FFCC_fsdt6', 'CFCF_fsdt6', 'FCFC_fsdt6', 'SSSS', 'CCCC', 'SSCC', 'CCSS', 'SCCC', 'CSSS', 'SCSC', 'CSCS', 'SSFF', 'FFSS', 'CCFS', 'CFCF', 'CCFF', 'FFCC', 'FCFC']
