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
from petram.mesh.mesh_model import Mesh1D
from petram.mfem_model import MFEM_PhysRoot
from petram.phys.wf.wf_model import WF
from petram.phys.wf.wf_model import WF_DefDomain
from petram.phys.wf.wf_constraints import WF_WeakDomainBilinConstraint
from petram.phys.wf.wf_constraints import WF_WeakDomainLinConstraint
from petram.phys.wf.wf_model import WF_DefBdry
from petram.phys.wf.wf_essential import WF_Essential
from petram.phys.wf.wf_model import WF_DefPoint
from petram.phys.wf.wf_model import WF_DefPair
from petram.mfem_model import MFEM_InitRoot
from petram.mfem_model import MFEM_PostProcessRoot
from petram.mfem_model import MFEM_SolverRoot
from petram.solver.solver_model import SolveStep
from petram.solver.std_solver_model import StdSolver
from petram.solver.superlu_model import SuperLU
from collections import OrderedDict

def make_model():
    obj1 = MFEM_ModelRoot()
    obj2 = obj1.add_node(name = "General", cls = MFEM_GeneralRoot)
    obj2.sel_index_txt = 'remaining'
    obj2.ns_name = "global"
    obj3 = obj1.add_node(name = "Geometry", cls = MFEM_GeomRoot)
    obj3.sel_index_txt = 'remaining'
    obj4 = obj1.add_node(name = "Mesh", cls = MFEM_MeshRoot)
    obj4.sel_index_txt = 'remaining'
    obj5 = obj4.add_node(name = "MeshGroup1", cls = MFEMMesh)
    obj5.sel_index_txt = 'remaining'
    obj6 = obj5.add_node(name = "Mesh1D1", cls = Mesh1D)
    obj6.sel_index_txt = 'remaining'
    obj6.length_txt = '1,1'
    obj6.nsegs_txt = '100, 100'
    obj7 = obj1.add_node(name = "Phys", cls = MFEM_PhysRoot)
    obj7.sel_index_txt = 'remaining'
    obj8 = obj7.add_node(name = "WF1", cls = WF)
    obj8.ndim = 1
    obj8.ind_vars = 'x, y, z'
    obj8.dim = 1
    obj9 = obj8.add_node(name = "Domain", cls = WF_DefDomain)
    obj9.sel_index_txt = 'remaining'
    obj10 = obj9.add_node(name = "WeakDomainBilinConstraint1", cls = WF_WeakDomainBilinConstraint)
    obj10.integrator = 'DiffusionIntegrator'
    obj10.coeff_lambda_txt = '1'
    obj10.sel_index_txt = '1,  2'
    obj10.paired_var = ('WF1', 0)
    obj11 = obj9.add_node(name = "WeakDomainLinConstraint1", cls = WF_WeakDomainLinConstraint)
    obj11.integrator = 'DomainLFIntegrator'
    obj11.coeff_lambda_txt = '1'
    obj11.sel_index_txt = '1,  2'
    obj12 = obj8.add_node(name = "Boundary", cls = WF_DefBdry)
    obj12.sel_index_txt = 'remaining'
    obj13 = obj12.add_node(name = "Essential1", cls = WF_Essential)
    obj13.sel_index_txt = '1,  3'
    obj14 = obj8.add_node(name = "Point", cls = WF_DefPoint)
    obj15 = obj8.add_node(name = "Pair", cls = WF_DefPair)
    obj16 = obj1.add_node(name = "InitialValue", cls = MFEM_InitRoot)
    obj16.sel_index_txt = 'remaining'
    obj17 = obj1.add_node(name = "PostProcess", cls = MFEM_PostProcessRoot)
    obj18 = obj1.add_node(name = "Solver", cls = MFEM_SolverRoot)
    obj18.sel_index_txt = 'remaining'
    obj19 = obj18.add_node(name = "SolveStep1", cls = SolveStep)
    obj20 = obj19.add_node(name = "StdSolver1", cls = StdSolver)
    obj20.phys_model = 'WF1'
    obj20.sel_index_txt = 'remaining'
    obj21 = obj20.add_node(name = "SuperLU1", cls = SuperLU)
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