#
# Copyright (c) 2025 Andreas Hofmann
# Licensed under the MIT license. See LICENSE file in the project root for details.
#



module DAEGenerator

    using ModelingToolkit
    using RuntimeGeneratedFunctions


    export generateDAEModelFile


    """
        generatedDAEModelFile(mtk_sys; modelname, filenames)

            Generate Julia file of Mass-Matrix DAE as ODEProblem to be used in the TrainingFramework
    """
    function generateDAEModelFile(mtk_sys::ODESystem; modelname::String="model", filename::String="generatedDAESys.jl")

        # generate ode problem from mtk ODESystem to get required information
        states = unknowns(mtk_sys)

        # this generates an overdetermined system, since only the actual states require initial values. Could be fixed by checking the LHS of the model equations for 0
        prob = ODEProblem(mtk_sys,zeros(length(states)),(0.0,1.0)) # would be better to have deeper analysis and check for algebraic constraints, e.g. via equations(mtk_sys)[i].lhs == 0

        params = prob.p # do not keep complete mtk_parameter_array but only actual values
        parameter_names = string.(parameters(mtk_sys))

        rhs = modelname * "_ode=" *string(RuntimeGeneratedFunctions.get_expression(prob.f.f.f_iip))
        # add network parameters p and stepExecuter object to pass normal parameters and custom functions
        rhs = replace(rhs, "___mtkparameters___"=>"p";count=1)
        rhs = replace(rhs,"t)"=>"t, se)";count=1)
        rhs = replace(rhs,"begin" => "begin\n\n\n\t\t\t___mtkparameters___ = se.penode_comp.penode_parameters\n\n"; count=1)


        obs = observed(mtk_sys)
        obs_array = []
        for entry in obs
            push!(obs_array,entry.lhs)
        end 

        obs_names = string.(obs_array)
        obs_rgf = ModelingToolkit.build_explicit_observed_function(mtk_sys,obs_array)
        obs_fun = modelname*"_obs=" * string(RuntimeGeneratedFunctions.get_expression(obs_rgf.f_oop))
        # add network parameters p and steExecuter object ot pass custom functions
        obs_fun = replace(obs_fun,"t)"=> "t, p, se)";count=1)

        # write file
        open(filename,"w") do file
        
            # write header
            write(file,"# automatically generated using DAEGenerator from TrainingFramework.jl\n\n")

            # write includes
            write(file, "using DifferentialEquations\n")
            write(file, "using ModelingToolkit\n") # some mtk specific functions might be in code w.r.t. array handling
            write(file, "using SymbolicUtils\n")
            write(file, "using NaNMath\n")
            write(file, "\n")

            # write function to get parameters
            write(file, "function get_$(modelname)_parameters()\n\n")
            write(file, "\tparam_values= $(params)\n")
            write(file, "\tparam_names= $(parameter_names)\n")
            write(file, "\treturn (param_values,param_names)\n")
            write(file, "end\n\n")

            # write function to get model state names
            write(file,"function get_$(modelname)_states()\n\n")
            write(file, "\tstate_names= $(string.(states))\n")
            write(file, "\treturn state_names\n")
            write(file, "end\n\n")

            #write function to get mass_matrix
            write(file, "function get_$(modelname)_mass_matrix()\n\n" )
            if isnothing(prob.f.mass_matrix)
                write(file,"\return nothing\n")
            else
                write(file,"\treturn $(prob.f.mass_matrix)\n")
            end
            write(file,"end\n\n")

            #write function to get rhs
            write(file, "function get_$(modelname)_rhs()\n\n")
            write(file, "\t$(rhs)\n\n")
            write(file, "\treturn $(modelname)_ode\n")
            write(file,"end\n\n")

            #write function to get obs
            write(file, "function get_$(modelname)_obs()\n\n")
            write(file, "\t$(obs_fun)\n\n")
            write(file, "\tobs_names = $(obs_names)\n\n")
            write(file, "\tobs_name_dict = Dict{String,Int64}()\n")
            write(file, "\tfor (i,sig) in enumerate(obs_names)\n")
            write(file, "\t\tobs_name_dict[sig] = i\n")
            write(file, "\tend\n\n")
            write(file, "\treturn ($(modelname)_obs, obs_names, obs_name_dict)\n")
            write(file,"end\n\n")

            #write function to calculate obs
            write(file, "function calc_$(modelname)_obs(ode_sol, obs_fun, ode_param, idx, network_param=nothing, se=nothing)\n\n")
            write(file, "\tobs_res = Vector{Vector{Any}}()\n")
            write(file, "\tfor i in 1:length(ode_sol.t)\n")
            write(file, "\t\t_u = ode_sol[i]\n")
            write(file, "\t\t_t = ode_sol.t[i]\n")
            write(file, "\t\tpush!(obs_res, obs_fun(_u,ode_param,_t,network_param,se))\n")
            write(file, "\tend\n")
            write(file, "\treturn [obs_res[i][idx] for i in 1:length(obs_res)]\n")
            write(file, "end\n\n")
        end
    end

end