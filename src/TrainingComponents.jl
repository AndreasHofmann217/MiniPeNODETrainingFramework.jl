#
# Copyright (c) 2025 Andreas Hofmann
# Licensed under the MIT license. See LICENSE file in the project root for details.
#

module TrainingComponents

    using DifferentialEquations
    using ReverseDiff
    using SciMLSensitivity
    using ..MeasurementComponents

    export PENODE_COMPONENTS, LOSS_COMPONENTS, GRAD_COMPONENTS, OPT_COMPONENTS, SOLVER_COMPONENTS, StepExecuter, TrainingManager


    mutable struct PENODE_COMPONENTS

        ode_fun::Union{Function,Nothing} # ODEFunction with interface f!(du,u,p,t,stepExecuter)
        penode_fun::Function # PeN-ODE Function with interface F!(du,u,p,t,stepExecuter)
        nn_fun::Union{Vector{Function},Nothing} # Neural Network functions called within ode_fun
        input_fun::Union{Nothing,Vector{Function}} # Input functions used within ode and pen-ode fun
        input_signals::Vector{String} # Names of the Inputs w.r.t. Measurement data    
        ode_parameters # parameters used within the odefunc - no type since derived from MTKParameter
        penode_parameters # parameters used within the penodefunc - no type since derived from MTKParameter
        ode_mass_matrix::Union{Matrix{Float64},Nothing}
        penode_mass_matrix::Union{Matrix{Float64},Nothing}
    end

    """ Constructor explicitly created for SHS workshop, to hide non-relevant inputs"""
    function PENODE_COMPONENTS(
        penode_fun::Function,
        penode_parameters,
        penode_mass_matrix::Union{Matrix{Float64},Nothing},
        input_signals::Vector{String},
        nn_fun::Vector{Function})

        return PENODE_COMPONENTS(nothing,penode_fun,nn_fun,nothing,input_signals,nothing,penode_parameters,nothing,penode_mass_matrix)
    end

    mutable struct LOSS_COMPONENTS

        ode_prob::Union{ODEProblem,Nothing}
        loss_fun::Function # loss function to be called with interface loss(p,steExecuter)
        loss_signal_mapping::Vector{Tuple{String,Int64}} # names of signals/stateID used within loss for accumulation; used to build reference data
        loss_idx::Union{Nothing,Vector{Int64}} # preprocess idx of states that are used within odeproblem/odefunction/solution
        sampling_rate::Float64 # sampling of results (saveat)
    end
    """ Constructor explicitly created for SHS workshop, to hide non-relevant inputs"""
    function LOSS_COMPONENTS(loss_fun::Function,loss_signal_mapping::Vector{Tuple{String,Int64}},loss_idx::Union{Nothing,Vector{Int64}},sampling_rate::Float64)
    
        return LOSS_COMPONENTS(nothing,loss_fun,loss_signal_mapping,loss_idx,sampling_rate)
    end

    mutable struct GRAD_COMPONENTS

        sensealg # algorithm to be used within ODE for calculating gradients
        grad_function!::Function # AD function to calculate gradients f!(grad,loss,p), i.e. ReverseDiff.gradient! or ForwardDiff.gradient!
    end

    """ Constructor explicitly created for SHS workshop, to hide non-relevant inputs"""
    function GRAD_COMPONENTS(;sensealg=ReverseDiffAdjoint(),grad_function= ReverseDiff.gradient!)
        
        return GRAD_COMPONENTS(sensealg,grad_function)
    end

    mutable struct OPT_COMPONENTS

        optimizer
        optimizer_state
    end

    mutable struct SOLVER_COMPONENTS

        solver
        abstol::Float64
        reltol::Float64
        maxiters::Float64
        tstops::Vector{Float64}
        callbacks
    end
    
    """ Constructor explicitly created for SHS workshop, to hide non-relevant inputs"""
    function SOLVER_COMPONENTS(solver,tstops;abstol=1e-6,reltol=1e-6,maxiters=2e7,callbacks=nothing)
        return SOLVER_COMPONENTS(solver,abstol,reltol,maxiters,tstops,callbacks)
    end

    mutable struct StepExecuter

        sample::Union{Sample,Measurement} # sample to be executed during step
        p_flat

        penode_comp::PENODE_COMPONENTS
        loss_comp::LOSS_COMPONENTS
        grad_comp::GRAD_COMPONENTS
        sol_comp::SOLVER_COMPONENTS

        comm_ch::Union{Nothing,Channel} # channel use to communicate results

    end

    mutable struct TrainingManager

        train_meas::Vector{Measurement}
        validation_meas::Vector{Measurement}

        p_flat

        penode_comp::PENODE_COMPONENTS
        loss_comp::LOSS_COMPONENTS
        grad_comp::GRAD_COMPONENTS
        sol_comp::SOLVER_COMPONENTS
        opt_comp::OPT_COMPONENTS

        training_samples::Union{Nothing,Vector{Sample}}
    end


end