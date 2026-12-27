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
from petram.mesh.mesh_model import Mesh3D
from petram.mfem_model import MFEM_PhysRoot
from petram.phys.wf.wf_model import WF
from petram.phys.wf.wf_model import WF_DefDomain
from petram.phys.wf.wf_constraints import WF_WeakDomainBilinConstraint
from petram.phys.wf.wf_constraints import WF_WeakDomainLinConstraint
from petram.phys.wf.wf_model import WF_DefBdry
from petram.phys.wf.wf_essential import WF_Essential
from petram.phys.wf.wf_model import WF_DefPoint
from petram.phys.wf.wf_model import WF_DefPair
from petram.phys.aux_variable import AUX_Variable
from petram.phys.wf.wf_constraints import WF_WeakPointLinConstraint
from petram.mfem_model import MFEM_InitRoot
from petram.mfem_model import MFEM_PostProcessRoot
from petram.mfem_model import MFEM_SolverRoot
from petram.solver.solver_model import SolveStep
from petram.solver.std_solver_model import StdSolver
from petram.solver.iterative_model import Iterative
from collections import OrderedDict

def make_model():
    saved_data_version = 1
    obj1 = MFEM_ModelRoot(use_saved_version=saved_data_version)
    obj1.pkg_versions = {'petram_rf': '26.12.26', 'petram': '26.12.26', 'petram_dpg': '26.6.29', 'petram_rfp': '26.12.3', 'petram_extra': '26.12.26', 'petram_ds': '1.4.0', 'petram_whp': '25.11.28'}
    obj2 = obj1.add_node(name = "General", cls = MFEM_GeneralRoot, version=saved_data_version)
    obj2.ns_name = "global"
    obj3 = obj1.add_node(name = "Geometry", cls = MFEM_GeomRoot, version=saved_data_version)
    obj4 = obj1.add_node(name = "Mesh", cls = MFEM_MeshRoot, version=saved_data_version)
    obj5 = obj4.add_node(name = "CartesianMesh", cls = MFEMMesh, version=saved_data_version)
    obj6 = obj5.add_node(name = "TwoCubes", cls = Mesh3D, version=saved_data_version)
    obj6.xlength_txt = '1, 1'
    obj6.xnsegs_txt = '5, 5'
    obj6.ynsegs_txt = '5'
    obj6.znsegs_txt = '5'
    obj7 = obj1.add_node(name = "Phys", cls = MFEM_PhysRoot, version=saved_data_version)
    obj8 = obj7.add_node(name = "LeftDiffusion", cls = WF, version=saved_data_version)
    obj8.sel_index_txt = '1'
    obj8.ndim = 3
    obj8.ind_vars = 'x, y, z'
    obj8.order_txt = '2'
    obj8.dim = 3
    obj8.dep_vars_base_txt = 'u_L'
    obj9 = obj8.add_node(name = "Domain", cls = WF_DefDomain, version=saved_data_version)
    obj10 = obj9.add_node(name = "Diffusion", cls = WF_WeakDomainBilinConstraint, version=saved_data_version)
    obj10.integrator = 'DiffusionIntegrator'
    obj10.coeff_lambda_txt = '1'
    obj10.sel_index_txt = '1'
    obj10.paired_var = ('LeftDiffusion', 0)
    obj11 = obj9.add_node(name = "VolumeLoad", cls = WF_WeakDomainLinConstraint, version=saved_data_version)
    obj11.integrator = 'DomainLFIntegrator'
    obj11.coeff_lambda_txt = '3'
    obj11.sel_index_txt = '1'
    obj12 = obj8.add_node(name = "Boundary", cls = WF_DefBdry, version=saved_data_version)
    obj13 = obj12.add_node(name = "ZeroValue", cls = WF_Essential, version=saved_data_version)
    obj13.sel_index_txt = '1'
    obj13.esse_value_txt = '0'
    obj14 = obj8.add_node(name = "Point", cls = WF_DefPoint, version=saved_data_version)
    obj15 = obj8.add_node(name = "Pair", cls = WF_DefPair, version=saved_data_version)
    obj16 = obj8.add_node(name = "IntegralConstraint", cls = AUX_Variable, version=saved_data_version)
    obj16.variable_name = 'lambda_L'
    obj16.aux_connection = OrderedDict({0: ('LeftDiffusion', 0)})
    obj16.oprt_diag_txt = '0'
    obj16.rhs_vec_txt = '2/3'
    obj16.oprt1_0_txt = '=integral("domain", [1])'
    obj16.oprt2_0_txt = '=integral("domain", [1])'
    obj16.oprt1_0 = '=integral("domain", [1])'
    obj16.oprt2_0 = '=integral("domain", [1])'
    obj17 = obj7.add_node(name = "LeftGradient", cls = WF, version=saved_data_version)
    obj17.sel_index_txt = '1'
    obj17.element = 'ND_FECollection'
    obj17.ndim = 3
    obj17.ind_vars = 'x, y, z'
    obj17.order_txt = '2'
    obj17.dim = 3
    obj17.dep_vars_base_txt = 'g_L'
    obj18 = obj17.add_node(name = "Domain", cls = WF_DefDomain, version=saved_data_version)
    obj19 = obj18.add_node(name = "VectorMass", cls = WF_WeakDomainBilinConstraint, version=saved_data_version)
    obj19.integrator = 'VectorFEMassIntegrator'
    obj19.coeff_lambda_txt = '-1'
    obj19.sel_index_txt = '1'
    obj19.paired_var = ('LeftGradient', 0)
    obj20 = obj18.add_node(name = "MixedGradient", cls = WF_WeakDomainBilinConstraint, version=saved_data_version)
    obj20.integrator = 'MixedVectorGradientIntegrator'
    obj20.coeff_lambda_txt = '1'
    obj20.sel_index_txt = '1'
    obj20.paired_var = ('LeftDiffusion', 0)
    obj21 = obj17.add_node(name = "Boundary", cls = WF_DefBdry, version=saved_data_version)
    obj22 = obj17.add_node(name = "Point", cls = WF_DefPoint, version=saved_data_version)
    obj23 = obj17.add_node(name = "Pair", cls = WF_DefPair, version=saved_data_version)
    obj24 = obj7.add_node(name = "RightDiffusion", cls = WF, version=saved_data_version)
    obj24.sel_index_txt = '2'
    obj24.ndim = 3
    obj24.ind_vars = 'x, y, z'
    obj24.order_txt = '2'
    obj24.dim = 3
    obj24.dep_vars_base_txt = 'u_R'
    obj25 = obj24.add_node(name = "Domain", cls = WF_DefDomain, version=saved_data_version)
    obj26 = obj25.add_node(name = "Diffusion", cls = WF_WeakDomainBilinConstraint, version=saved_data_version)
    obj26.integrator = 'DiffusionIntegrator'
    obj26.coeff_lambda_txt = '2'
    obj26.sel_index_txt = '2'
    obj26.paired_var = ('RightDiffusion', 0)
    obj27 = obj24.add_node(name = "Boundary", cls = WF_DefBdry, version=saved_data_version)
    obj28 = obj27.add_node(name = "ZeroValue", cls = WF_Essential, version=saved_data_version)
    obj28.sel_index_txt = '3'
    obj28.esse_value_txt = '0'
    obj29 = obj24.add_node(name = "Point", cls = WF_DefPoint, version=saved_data_version)
    obj30 = obj29.add_node(name = "PointLoad", cls = WF_WeakPointLinConstraint, version=saved_data_version)
    obj30.integrator = 'DomainLFIntegrator'
    obj30.coeff_lambda_txt = '1'
    obj30.sel_readonly = False
    obj30.pos_txt = '[source_point]'
    obj31 = obj24.add_node(name = "Pair", cls = WF_DefPair, version=saved_data_version)
    obj32 = obj24.add_node(name = "PointConstraint", cls = AUX_Variable, version=saved_data_version)
    obj32.variable_name = 'lambda_R'
    obj32.aux_connection = OrderedDict({0: ('RightDiffusion', 0)})
    obj32.oprt_diag_txt = '0'
    obj32.rhs_vec_txt = '1/4'
    obj32.oprt1_0_txt = '=delta(*constraint_point)'
    obj32.oprt2_0_txt = '=delta(*constraint_point)'
    obj32.oprt1_0 = '=delta(*constraint_point)'
    obj32.oprt2_0 = '=delta(*constraint_point)'
    obj33 = obj1.add_node(name = "InitialValue", cls = MFEM_InitRoot, version=saved_data_version)
    obj34 = obj1.add_node(name = "PostProcess", cls = MFEM_PostProcessRoot, version=saved_data_version)
    obj35 = obj1.add_node(name = "Solver", cls = MFEM_SolverRoot, version=saved_data_version)
    obj36 = obj35.add_node(name = "Stationary", cls = SolveStep, version=saved_data_version)
    obj37 = obj36.add_node(name = "SolveDiffusion", cls = StdSolver, version=saved_data_version)
    obj37.phys_model = 'LeftDiffusion, LeftGradient, RightDiffusion'
    obj38 = obj37.add_node(name = "Iterative", cls = Iterative, version=saved_data_version)
    obj38.log_level = 1
    obj38.maxiter = 800
    obj38.reltol = 1e-12
    obj38.abstol = 1e-13
    obj38.kdim = 350
    obj38.preconditioners = [('u_L', ['GS', 'GS']), ('g_L', ['GS', 'GS']), ('u_R', ['GS', 'GS']), ('lambda_L', ['None', 'None']), ('lambda_R', ['None', 'None'])]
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