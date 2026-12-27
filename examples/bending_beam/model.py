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
from petram.geom.gmsh_geom_model import GmshGeom
from petram.geom.geom_primitives import Circle
from petram.geom.geom_primitives import Rect
from petram.geom.geom_primitives import Extrude
from petram.mfem_model import MFEM_MeshRoot
from petram.mesh.mesh_model import MFEMMesh
from petram.mesh.mesh_model import MeshFile
from petram.mesh.gmsh_mesh_model import GmshMesh
from petram.mesh.gmsh_mesh_actions import TransfiniteLine
from petram.mesh.gmsh_mesh_actions import FreeVolume
from petram.mfem_model import MFEM_PhysRoot
from petram.phys.wf.wf_model import WF
from petram.phys.wf.wf_model import WF_DefDomain
from petram.phys.wf.wf_constraints import WF_WeakDomainBilinConstraint
from petram.phys.wf.wf_model import WF_DefBdry
from petram.phys.wf.wf_essential import WF_Essential
from petram.phys.wf.wf_constraints import WF_WeakBdryLinConstraint
from petram.phys.wf.wf_model import WF_DefPoint
from petram.phys.wf.wf_model import WF_DefPair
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
    obj2 = obj1.add_node(name = "General", cls = MFEM_GeneralRoot, version=saved_data_version)
    obj2.sel_index_txt = 'remaining'
    obj2.ns_name = "global"
    obj3 = obj1.add_node(name = "Geometry", cls = MFEM_GeomRoot, version=saved_data_version)
    obj3.sel_index_txt = 'remaining'
    obj4 = obj3.add_node(name = "GmshGeom1", cls = GmshGeom, version=saved_data_version)
    obj4.sel_index_txt = 'remaining'
    obj4.geom_timestamp = 'Thu Apr 12 13:10:13 2018'
    obj5 = obj4.add_node(name = "Circle1", cls = Circle, version=saved_data_version)
    obj5.enabled = False
    obj5.sel_index_txt = 'remaining'
    obj5.center_m_txt = '[0, 0, 0]'
    obj5.ax1_m_txt = '[1, 0, 0]'
    obj5.ax2_m_txt = '[0, 1, 0]'
    obj6 = obj4.add_node(name = "Rect1", cls = Rect, version=saved_data_version)
    obj6.sel_index_txt = 'remaining'
    obj6.corner_m_txt = '[0, 0, 0]'
    obj6.edge1_m_txt = '[1, 0, 0]'
    obj6.edge2_m_txt = '[0, 1, 0]'
    obj7 = obj4.add_node(name = "Extrude1", cls = Extrude, version=saved_data_version)
    obj7.sel_index_txt = 'remaining'
    obj7.ex_target_txt = 'rec1'
    obj7.taxis_m_txt = '[0, 0, 1]'
    obj7.exlen_txt = '4'
    obj8 = obj4.add_node(name = "Extrude2", cls = Extrude, version=saved_data_version)
    obj8.sel_index_txt = 'remaining'
    obj8.ex_target_txt = 'rec2'
    obj8.taxis_m_txt = '[0, 0, 1]'
    obj8.exlen_txt = '4'
    obj9 = obj1.add_node(name = "Mesh", cls = MFEM_MeshRoot, version=saved_data_version)
    obj9.sel_index_txt = 'remaining'
    obj10 = obj9.add_node(name = "MeshGroup1", cls = MFEMMesh, version=saved_data_version)
    obj10.sel_index_txt = 'remaining'
    obj11 = obj10.add_node(name = "MeshFile1", cls = MeshFile, version=saved_data_version)
    obj11.sel_index_txt = 'remaining'
    obj11.path = '{source}/../mesh/beam.msh'
    obj11.refine = 1
    obj12 = obj9.add_node(name = "GmshMesh1", cls = GmshMesh, version=saved_data_version)
    obj12.sel_index_txt = 'remaining'
    obj12.geom_timestamp = 'Thu Apr 12 13:09:38 2018'
    obj12.clmax_txt = '1.0'
    obj12.clmin_txt = '1.0'
    obj13 = obj12.add_node(name = "TransfiniteLine1", cls = TransfiniteLine, version=saved_data_version)
    obj13.sel_index_txt = 'remaining'
    obj13.geom_id_txt = '5, 10, 13, 18, 6, 8, 14,16'
    obj13.num_seg_txt = '5'
    obj13.progression_txt = '0.0'
    obj13.bump_txt = '0.0'
    obj14 = obj12.add_node(name = "FreeVolume1", cls = FreeVolume, version=saved_data_version)
    obj14.enabled = False
    obj14.sel_index_txt = 'remaining'
    obj14.geom_id_txt = '5, 6, 10,8'
    obj14.clmax_txt = '9'
    obj14.clmin_txt = '0.0'
    obj14.embed_s_txt = '0.0'
    obj15 = obj12.add_node(name = "TransfiniteLine2", cls = TransfiniteLine, version=saved_data_version)
    obj15.sel_index_txt = 'remaining'
    obj15.num_seg_txt = '2'
    obj15.progression_txt = '0.0'
    obj15.bump_txt = '0.0'
    obj16 = obj12.add_node(name = "FreeVolume2", cls = FreeVolume, version=saved_data_version)
    obj16.sel_index_txt = 'remaining'
    obj16.clmax_txt = '1'
    obj16.clmin_txt = '1'
    obj17 = obj1.add_node(name = "Phys", cls = MFEM_PhysRoot, version=saved_data_version)
    obj17.sel_index_txt = 'remaining'
    obj18 = obj17.add_node(name = "WF1", cls = WF, version=saved_data_version)
    obj18.vdim = 3
    obj18.ndim = 3
    obj18.ind_vars = 'x, y, z'
    obj18.dim = 3
    obj18.dep_vars_base_txt = 'U,V,W'
    obj19 = obj18.add_node(name = "Domain", cls = WF_DefDomain, version=saved_data_version)
    obj19.sel_readonly = True
    obj19.sel_index_txt = 'remaining'
    obj20 = obj19.add_node(name = "WeakDomainBilinConstraint1", cls = WF_WeakDomainBilinConstraint, version=saved_data_version)
    obj20.integrator = 'ElasticityIntegrator'
    obj20.coeff_lambda_txt = '1,1'
    obj20.sel_index_txt = '1'
    obj20.paired_var = ('WF1', 0)
    obj21 = obj19.add_node(name = "WeakDomainBilinConstraint2", cls = WF_WeakDomainBilinConstraint, version=saved_data_version)
    obj21.integrator = 'ElasticityIntegrator'
    obj21.coeff_lambda_txt = '50, 50'
    obj21.sel_index_txt = ' 2'
    obj21.paired_var = ('WF1', 0)
    obj22 = obj18.add_node(name = "Boundary", cls = WF_DefBdry, version=saved_data_version)
    obj22.sel_index_txt = 'remaining'
    obj23 = obj22.add_node(name = "Essential1", cls = WF_Essential, version=saved_data_version)
    obj23.sel_index_txt = '11'
    obj23.esse_value_txt = '0, 1, 0'
    obj24 = obj22.add_node(name = "WeakBdryLinConstraint1", cls = WF_WeakBdryLinConstraint, version=saved_data_version)
    obj24.coeff_type = 'Vector'
    obj24.integrator = 'VectorBoundaryLFIntegrator'
    obj24.coeff_lambda_txt = '0.0, -0.02, 0.0'
    obj24.sel_index_txt = '1'
    obj25 = obj22.add_node(name = "Essential2", cls = WF_Essential, version=saved_data_version)
    obj25.enabled = False
    obj25.sel_index_txt = '10'
    obj25.esse_value_txt = '0.0, 0.0'
    obj25.esse_vdim_txt = '0, 2'
    obj26 = obj18.add_node(name = "Point", cls = WF_DefPoint, version=saved_data_version)
    obj27 = obj18.add_node(name = "Pair", cls = WF_DefPair, version=saved_data_version)
    obj28 = obj1.add_node(name = "InitialValue", cls = MFEM_InitRoot, version=saved_data_version)
    obj28.sel_index_txt = 'remaining'
    obj29 = obj1.add_node(name = "PostProcess", cls = MFEM_PostProcessRoot, version=saved_data_version)
    obj30 = obj1.add_node(name = "Solver", cls = MFEM_SolverRoot, version=saved_data_version)
    obj30.sel_index_txt = 'remaining'
    obj31 = obj30.add_node(name = "SolveStep1", cls = SolveStep, version=saved_data_version)
    obj32 = obj31.add_node(name = "StdSolver1", cls = StdSolver, version=saved_data_version)
    obj32.phys_model = 'WF1'
    obj32.sel_index_txt = 'remaining'
    obj33 = obj32.add_node(name = "Iterative1", cls = Iterative, version=saved_data_version)
    obj33.maxiter = 10000
    obj33.reltol = 1e-09
    obj33.abstol = 1e-09
    obj33.kdim = 200
    obj33.preconditioners = [('UVW', ['GS', 'GS'])]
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