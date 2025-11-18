#
# Copyright (c) 2025 Andreas Hofmann
# Licensed under the MIT license. See LICENSE file in the project root for details.
#

module Plotting

    export plotSignal

    using ..MeasurementComponents
    using PlotlyJS


    function plotSignal(signal::Signal)

        _plot = plot(Layout(title=signal.name))
        display(_plot)
        trace = scattergl(;x=signal.time, y=signal.value)
        addtraces!(_plot,trace)  
    end

    function plotSignal(measurement::Measurement, signal::String)
    
        plotSignal(measurement.signals[signal])
    end



end