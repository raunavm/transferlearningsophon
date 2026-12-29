@title@
Numerical supplement

The label sets, the sampling of the pretraining jets and the result of every trained model behind the tables and the
text of the paper. Nothing here needs jet data or a trained model.

  python3 reproduce.py        (Python 3.9 or later, standard library only)

prints the mean, the sample standard deviation and the differences of every quantity in measurements.csv. The output is
stored in comparisons.txt.

Not included: the terms from resampled test jets that enter some uncertainties (appendices @app:training@ and @app:mass@), among them those of every ratio, the ROC curves of
figures @fig:boundary@, @fig:attentiveboundary@, @fig:resonancecurves@ and @fig:otherpairs@, and the values of table @tab:published@ taken from other papers.


FILES

measurements.csv   One value per trained model.
    quantity         what is measured. Accuracy, recall and efficiency are in percent; a rejection is the inverse
                     background efficiency; a mass response is the estimated mass over the generator-level mass, given
                     by its median and its 15.9% and 84.1% quantiles over the test jets.
    readout          how the pretrained network is used (section @sec:probes@ of the paper).
    training_jets    target number of labeled jets the readout is trained on. JetClass-II targets are limited by class
                     availability: 1,000,000 stands for @VProbeNTrain@ jets, 300,000 for @VSzJcTwoShortJets@ and 100,000 for @N1e5@.
                     Empty where one fixed sample is used (appendix @app:training@).
    label_set        the pretraining label set, named as in the paper.
    run              number of the pretraining run. For the nested label sets, equal run numbers share the initial
                     weights and the order of the jets. For "17 classes (random)" it is the number of the grouping, as
                     in label_maps.csv, and each grouping has one run.
    value            the value of that run.

    quantity                                           in the paper
    JetClass-II and JetClass accuracy                  tables @tab:probes@, @tab:mlpgap@, @tab:attnsmall@ and @tab:size@, figures @fig:rankings@, @fig:finetune@ and @fig:probescaling@
    top tagging, quark-gluon                           tables @tab:probes@ and @tab:published@, figure @fig:probescaling@
    pretraining validation accuracy                    table @tab:auxmass@, the checkpoint used
    background rejection at 90% signal efficiency      table @tab:flavrej@, one probe for each pair
    background rejection, large test samples           tables @tab:bigrejection@ and @tab:charmratio@, figures @fig:rankings@ and @fig:boundary@
    signal efficiency at 1% background                 table @tab:rejninety@, figure @fig:rankings@
    JetClass recall                                    figure @fig:transfer@
    resonance benchmark                                table @tab:resonance@
    mass response and resolution                       table @tab:mass@
    models with a mass target                           table @tab:auxmass@

pretraining_validation.csv   Accuracy on the validation jets after each pretraining epoch, in percent, on the classes of
    the model's own label set (figure @fig:validation@). Epochs are counted from one.

label_maps.csv   One row per JetClass-II class. class_index and class_name are those of JetClass-II. training_fraction is
    the share of the class among the jets seen in 20 pretraining epochs (204,800,000 draws, repeated jets included).
    sampling_group is the group whose weight the class is drawn with, the same for every label set. The remaining columns
    give the class of each label set, counted from zero (table @tab:classmap@ counts from one). The random groupings are
    described in appendix @app:random@ and the three flavor-boundary groupings in appendix @app:flavor@.

jetclass2_recall.csv   The fraction of the jets of each JetClass-II class that the linear probe on the class token identifies, in
    percent, one column per model. "merged in 43 classes" and "merged in 17 classes" give the category of the class in
    table @tab:eone@.

sampling_groups.csv   The 30 sampling groups and their relative weights before normalization.

sample_counts.csv   Jets of each JetClass-II class available for training the readouts and for testing, and the number
    used in the multiclass test sample (at most 5,000 per class).


LICENSE AND CITATION
    [to be added by the authors]
