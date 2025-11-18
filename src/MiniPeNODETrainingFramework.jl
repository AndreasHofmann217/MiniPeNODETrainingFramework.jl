#
# Copyright (c) 2025 Andreas Hofmann
# Licensed under the MIT license. See LICENSE file in the project root for details.
#

module MiniPeNODETrainingFramework

    export Signal, Measurement, Sample, getStates, getInputFunctions, generateSamples, generateMeasurementFromHDF5
    include("MeasurementComponents.jl")
    import  .MeasurementComponents.Signal
    import  .MeasurementComponents.Measurement
    import  .MeasurementComponents.Sample
    import  .MeasurementComponents.getStates
    import  .MeasurementComponents.getInputFunctions
    import  .MeasurementComponents.generateSamples
    import . MeasurementComponents.generateMeasurementFromHDF5
    
    export PENODE_COMPONENTS, LOSS_COMPONENTS, GRAD_COMPONENTS, OPT_COMPONENTS, SOLVER_COMPONENTS, StepExecuter, TrainingManager
    include("TrainingComponents.jl")
    import .TrainingComponents.PENODE_COMPONENTS
    import .TrainingComponents.LOSS_COMPONENTS
    import .TrainingComponents.GRAD_COMPONENTS
    import .TrainingComponents.OPT_COMPONENTS
    import .TrainingComponents.SOLVER_COMPONENTS
    import .TrainingComponents.StepExecuter
    import .TrainingComponents.TrainingManager


    export doStep, calculateLoss, simulateMeasurements
    include("TrainingMethods.jl")
    import .TrainingMethods.doStep
    import .TrainingMethods.calculateLoss
    import .TrainingMethods.simulateMeasurements

    export MeanStdNormalizerLayer, MeanStdUnNormalizerLayer
    include("CustomLuxLayer.jl")
    import .CustomLuxLayer.MeanStdNormalizerLayer
    import .CustomLuxLayer.MeanStdUnNormalizerLayer

    export generateDAEModelFile
    include("DAEGenerator.jl")
    import .DAEGenerator.generateDAEModelFile

    export plotSignal
    include("Plotting.jl")
    import .Plotting.plotSignal

    export loss_MAE, loss_MSE
    include("Losses.jl")
    import .Losses.loss_MAE
    import .Losses.loss_MSE



end 