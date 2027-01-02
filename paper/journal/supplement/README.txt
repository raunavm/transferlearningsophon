@title@
Numerical supplement

The label sets, the sampling of the pretraining jets and the result of every trained model behind the tables and figures
of the paper. Nothing here needs jet data or a trained model.

  python3 reproduce.py        (Python 3.9 or later, standard library only)

prints the mean, the sample standard deviation and the differences of every quantity in measurements.csv. Its output is
stored in comparisons.txt. The models without an entry are those that the paper marks as awaited.

Not included: the part of an uncertainty that comes from the finite number of test jets (appendix @app:uncertainties@), the
curves of figures @fig:charm@, @fig:labels@ and @fig:labelcurves@, and the values of table @tab:published@ that are taken from other papers.


FILES

measurements.csv   One value per trained model.
    quantity         what is measured. Accuracy, efficiency and mass resolution are in percent. A rejection is the inverse
                     of the share of background jets that are kept.
    readout          what reads the pretrained network, or that it is fine-tuned (appendix @app:probes@).
    training_jets    number of labeled jets. Some classes of JetClass-II run out of jets, so that 1,000,000 stands for
                     @VProbeNTrain@ jets, 300,000 for @VSzJcTwoShortJets@ and 100,000 for @N1e5@. Empty for the opening angle, the
                     jet mass and the resonances, whose samples are described in appendices @app:angle@ and @app:resonances@.
    label_set        the pretraining, named as in the paper.
    run              number of the pretraining run. For the nested label sets, equal run numbers share the initial weights
                     and the order of the jets. For "17 classes (random)" it is the number of the grouping, as in
                     label_maps.csv, and each grouping has one run.
    value            the value of that run.

    quantity                                           in the paper
    JetClass-II and JetClass accuracy                  tables @tab:readouts@, @tab:datasets@, @tab:sizes@, @tab:masstarget@ and @tab:fresh@, figure @fig:accuracy@
    top tagging, quark-gluon                           tables @tab:benchmarks@, @tab:datasets@, @tab:masstarget@ and @tab:published@
    background rejection                               tables @tab:charm@, @tab:charmratio@ and @tab:light@, figures @fig:charm@ and @fig:labels@
    signal efficiency at 1% background                 tables @tab:charm@, @tab:light@ and @tab:masstarget@; the other pairs of
                                                       jet types only here
    opening angle, jet mass                            tables @tab:unnamed@ and @tab:masstarget@, figure @fig:unnamed@
    resonances                                         tables @tab:resonance@ and @tab:masstarget@, figure @fig:unnamed@

pretraining_validation.csv   Accuracy on the validation jets after each pretraining epoch, in percent, on the labels that
    the model was pretrained with (figure @fig:validation@). Epochs are counted from one.

label_maps.csv   One row per JetClass-II class. class_index and class_name are those of JetClass-II. training_fraction is
    the share of the class among the jets seen in 20 pretraining epochs (204,800,000 draws, repeated jets included).
    sampling_group is the group whose weight the class is drawn with, the same for every label set. The remaining columns
    give the class of each label set, counted from zero (table @tab:classmap@ counts from one). The random groupings are
    described in appendix @app:random@ and the flavor-boundary groupings in appendix @app:flavor@.

sampling_groups.csv   The 30 sampling groups and their relative weights before normalization.

sample_counts.csv   Jets of each JetClass-II class available for the labeled training samples and for testing, and the
    number used in the test sample (at most 5,000 per class).


LICENSE AND CITATION
    [to be added by the authors]
