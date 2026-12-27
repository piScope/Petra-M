import os
import os

if __name__=="__main__":
    from mfem.common.arg_parser import ArgParser
    parser = ArgParser(description="PetraM sciprt")
    parser.add_argument("-s", "--force-serial", 
                     action = "store_true", 
                     default = True,
                     help="Use serial model even if nproc > 1.")
    parser.add_argument("-p", "--force-parallel", 
                     action = "store_true", 
                     default = False,
                     help="Use parallel model even if nproc = 1.")
    parser.add_argument("-d", "--debug-param", 
                     action = "store", 
                     default = 1, type=int) 

    args = parser.parse_args()
    if args.force_parallel:
        use_parallel = True
        args.force_serial = False
    else:
        use_parallel = False

    import  petram.mfem_config as mfem_config
    mfem_config.use_parallel = use_parallel
    debug_level=args.debug_param

    os.environ["PETRAM_ARRAY_ID"] = "0"
    os.environ["PETRAM_ARRAY_COUNT"] = "1"

# this is needed if this file is being imported
if not "use_parallel" in locals():
    use_parallel = False
#set default parallel/serial flag
if use_parallel:
    from mpi4py import MPI
    num_proc = MPI.COMM_WORLD.size
    myid = MPI.COMM_WORLD.rank
else:
    myid = 0
    num_proc = 1

from numpy import sin
from numpy import cos
from numpy import tan
from petram.helper.variables import cosd
from petram.helper.variables import sind
from petram.helper.variables import tand
from numpy import arctan
from numpy import arctan2
from numpy import exp
from numpy import log10
from numpy import log
from numpy import log2
from numpy import sqrt
from numpy import abs
from numpy import conj
from numpy import real
from numpy import imag
from numpy import sum
from numpy import dot
from numpy import vdot
from numpy import array
from numpy import cross
from numpy import min
from numpy import sign
from numpy import ones
from numpy import eye
from numpy import diag
from numpy import zeros
from numpy.linalg import inv
from numpy.linalg import norm
from numpy import linspace
from numpy import logspace
from numpy import hstack
from numpy import vstack
from numpy import dstack
from numpy import stack
from petram.solver.parametric_scanner import Scan

from petram.mfem_model import MFEM_ModelRoot
from petram.mfem_model import MFEM_GeneralRoot
from petram.mfem_model import MFEM_GeomRoot
from petram.mfem_model import MFEM_MeshRoot
from petram.mesh.mesh_model import MFEMMesh
from petram.mesh.mesh_model import MeshFile
from petram.mfem_model import MFEM_PhysRoot
from petram.phys.wf.wf_model import WF
from petram.phys.wf.wf_model import WF_DefDomain
from petram.phys.wf.wf_constraints import WF_WeakDomainBilinConstraint
from petram.phys.wf.wf_constraints import WF_WeakDomainLinConstraint
from petram.phys.wf.wf_model import WF_DefBdry
from petram.phys.wf.wf_essential import WF_Essential
from petram.phys.wf.wf_model import WF_DefPoint
from petram.phys.wf.wf_model import WF_DefPair
from petram.phys.projection import DomainProjection
from petram.phys.aux_variable import AUX_Variable
from petram.mfem_model import MFEM_InitRoot
from petram.init_model import InitSetting
from petram.mfem_model import MFEM_PostProcessRoot
from petram.mfem_model import MFEM_SolverRoot
from petram.solver.solver_model import SolveStep
from petram.solver.std_solver_model import StdSolver
from petram.solver.iterative_model import Iterative
from collections import OrderedDict

def make_model():
    saved_data_version = 1
    obj1 = MFEM_ModelRoot(use_saved_version=saved_data_version)
    obj2 = obj1.add_node(name = "General", cls = MFEM_GeneralRoot, version=saved_data_version)
    obj2.sel_index_txt = 'remaining'
    obj2.ns_name = "global"
    obj3 = obj1.add_node(name = "Geometry", cls = MFEM_GeomRoot, version=saved_data_version)
    obj3.sel_index_txt = 'remaining'
    obj4 = obj1.add_node(name = "Mesh", cls = MFEM_MeshRoot, version=saved_data_version)
    obj4.sel_index_txt = 'remaining'
    obj5 = obj4.add_node(name = "MeshGroup2", cls = MFEMMesh, version=saved_data_version)
    obj5.sel_index_txt = 'remaining'
    obj6 = obj5.add_node(name = "MeshFile1", cls = MeshFile, version=saved_data_version)
    obj6.sel_index_txt = 'remaining'
    obj6.path = '{source}/../mesh/boxbox.msh'
    obj6.refine = 1
    obj7 = obj1.add_node(name = "Phys", cls = MFEM_PhysRoot, version=saved_data_version)
    obj7.sel_index_txt = 'remaining'
    obj8 = obj7.add_node(name = "WF1", cls = WF, version=saved_data_version)
    obj8.sel_index_txt = '2'
    obj8.dep_vars_base_txt = 'v'
    obj9 = obj8.add_node(name = "Domain", cls = WF_DefDomain, version=saved_data_version)
    obj9.sel_readonly = True
    obj9.sel_index_txt = 'remaining'
    obj10 = obj9.add_node(name = "Diffusion", cls = WF_WeakDomainBilinConstraint, version=saved_data_version)
    obj10.integrator = 'DiffusionIntegrator'
    obj10.coeff_lambda_txt = '1.0'
    obj10.sel_index_txt = '2'
    obj10.v_init_txt = '100'
    obj10.use_v_init = True
    obj10.paired_var = ('WF1', 0)
    obj11 = obj9.add_node(name = "Convection", cls = WF_WeakDomainBilinConstraint, version=saved_data_version)
    obj11.coeff_type = 'Vector'
    obj11.integrator = 'ConvectionIntegrator'
    obj11.coeff_lambda_txt = '=[10.0*(abs(x-0.5) < 0.25), 0.0]'
    obj11.sel_index_txt = '2'
    obj11.v_init_txt = '100'
    obj11.use_v_init = True
    obj11.paired_var = ('WF1', 0)
    obj12 = obj9.add_node(name = "WeakDomainLinConstraint1", cls = WF_WeakDomainLinConstraint, version=saved_data_version)
    obj12.integrator = 'DomainLFIntegrator'
    obj12.coeff_lambda_txt = '1.0'
    obj12.enabled = False
    obj12.sel_index_txt = '2'
    obj12.v_init_txt = '10'
    obj13 = obj8.add_node(name = "Boundary", cls = WF_DefBdry, version=saved_data_version)
    obj14 = obj13.add_node(name = "Essential1", cls = WF_Essential, version=saved_data_version)
    obj14.sel_index_txt = '2'
    obj14.esse_value_txt = '1'
    obj15 = obj13.add_node(name = "Essential2", cls = WF_Essential, version=saved_data_version)
    obj15.sel_index_txt = '3'
    obj16 = obj8.add_node(name = "Point", cls = WF_DefPoint, version=saved_data_version)
    obj17 = obj8.add_node(name = "Pair", cls = WF_DefPair, version=saved_data_version)
    obj18 = obj17.add_node(name = "DomainProjection1", cls = DomainProjection, version=saved_data_version)
    obj18.prj_factor_txt = array(b'', dtype='|S1')
    obj18.mapping_tol_txt = array(b'', dtype='|S1')
    obj19 = obj8.add_node(name = "Variable1", cls = AUX_Variable, version=saved_data_version)
    obj19.sel_index_txt = 'remaining'
    obj19.variable_name = 'int_v'
    obj19.aux_connection = OrderedDict({0: ('WF1', 0)})
    obj19.oprt_diag_txt = '-1'
    obj19.rhs_vec_txt = '0'
    obj19.oprt1_0_txt = '=integral("domain", "all")'
    obj19.oprt1_0 = '=integral("domain", "all")'
    obj19.oprt2_0 = ''
    obj19.oprt2_0_txt = ''
    obj20 = obj1.add_node(name = "InitialValue", cls = MFEM_InitRoot, version=saved_data_version)
    obj20.sel_index_txt = 'remaining'
    obj21 = obj20.add_node(name = "InitSetting1", cls = InitSetting, version=saved_data_version)
    obj21.sel_index_txt = 'remaining'
    obj21.phys_model = 'WF1'
    obj21.init_value_txt = '0.0'
    obj22 = obj1.add_node(name = "PostProcess", cls = MFEM_PostProcessRoot, version=saved_data_version)
    obj23 = obj1.add_node(name = "Solver", cls = MFEM_SolverRoot, version=saved_data_version)
    obj23.sel_index_txt = 'remaining'
    obj24 = obj23.add_node(name = "SolveStep1", cls = SolveStep, version=saved_data_version)
    obj25 = obj24.add_node(name = "StdSolver1", cls = StdSolver, version=saved_data_version)
    obj25.phys_model = 'WF1'
    obj26 = obj25.add_node(name = "Iterative1", cls = Iterative, version=saved_data_version)
    obj26.solver_type = 'BiCGSTAB'
    obj26.log_level = 1
    obj26.maxiter = 400
    obj26.reltol = 1e-10
    obj26.abstol = 1e-10
    obj26.preconditioners = [('v', ['GS()', 'GS()']), ('int_v', ['None', 'None'])]
    source_dir = os.path.dirname(os.path.realpath(__file__))
    obj1['General'].model_source = source_dir
    return obj1

if __name__ == "__main__":
    if (myid == 0): parser.print_options(args)

    import time, datetime
    stime = time.time()
    
    if mfem_config.use_parallel:
        from petram.engine import ParallelEngine as Eng
    else:
        from petram.engine import SerialEngine as Eng
    
    import petram.debug as debug
    debug.set_debug_level(debug_level)
    
    model = make_model()
    model.root_path = os.getcwd()
    model.model_path = os.getcwd()
    
    eng = Eng(model = model)
    eng.show_environment()
    
    solvers = eng.run_build_ns()
    
    is_first = True
    for s in solvers:
        s.run(eng, is_first=is_first)
        is_first=False
    
    eng.show_variables()
    if myid == 0:
        print("End Time " + 
              datetime.datetime.now().strftime("%Y_%m_%d_%H_%M_%S_%f"))
        print("Total Elapsed Time: " + str(time.time()-stime) + "s")
        print("Petra-M Normal End")