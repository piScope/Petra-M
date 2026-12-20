"""
Standalone construction of conforming meshes with paired internal cuts.

The input mesh is unchanged. Cuts follow attributed internal faces (edges
in 2D); domain attributes do not identify their sides. See BaseP_21 and
BaseR_21 in dev_docs/Petra for the prototype contract and validation scope.
"""

import argparse
from collections import defaultdict, deque
import io
import json
from pathlib import Path

import numpy as np


class CutMeshError(ValueError):
    """
    A cut request cannot be represented by the supported topology.
    """


class _UnionFind:
    def __init__(self, values):
        self.parent = {value: value for value in values}

    def find(self, value):
        parent = self.parent
        while parent[value] != value:
            parent[value] = parent[parent[value]]
            value = parent[value]
        return value

    def join(self, first, second):
        first, second = self.find(first), self.find(second)
        self.parent[max(first, second)] = min(first, second)


def _canonical(vertices):
    """
    Canonical cyclic order independent of source face orientation.
    """
    vertices = tuple(vertices)
    if len(vertices) == 2:
        return tuple(sorted(vertices))
    return min(order[i:] + order[:i]
               for order in (vertices, vertices[::-1])
               for i in range(len(order)))


def _sign(vertices, reference):
    """
    Compare oriented edge or face vertex cycles.
    """
    vertices, reference = tuple(vertices), tuple(reference)
    if len(vertices) == 2:
        return 1 if vertices == reference else -1
    return 1 if any(vertices[i:] + vertices[:i] == reference
                    for i in range(len(vertices))) else -1


def _ridges(vertices, dim):
    """
    Oriented boundary of a selected face: vertices in 2D, edges in 3D.
    """
    if dim == 2:
        return [((vertices[0],), -1), ((vertices[1],), 1)]
    return [(tuple(sorted((a, b))), 1 if a < b else -1)
            for a, b in zip(vertices, vertices[1:] + vertices[:1])]


def _topology(mesh):
    """
    Extract local cells, oriented cell faces, and attributed boundaries.
    """
    dim = mesh.Dimension()
    faces = {f: {'vertices': _canonical(mesh.GetFaceVertices(f)), 'cells': {}}
             for f in range(mesh.GetNumFaces())}
    cells = []
    for e in range(mesh.GetNE()):
        vertices = tuple(mesh.GetElementVertices(e))
        if dim == 2:
            ids, _ = mesh.GetElementEdges(e)
            orders = [vertices[i:i + 2] if i < len(vertices) - 1
                      else (vertices[-1], vertices[0])
                      for i in range(len(vertices))]
        else:
            ids, orientations = mesh.GetElementFaces(e)
            orders = [tuple(mesh.GetFaceVertices(f))[::(-1 if o % 2 else 1)]
                      for f, o in zip(ids, orientations)]
        for local, (f, order) in enumerate(zip(ids, orders)):
            faces[f]['cells'][e] = (local, _sign(order, faces[f]['vertices']))
        cells.append({'vertices': vertices,
                      'geometry': mesh.GetElementBaseGeometry(e),
                      'attribute': mesh.GetAttribute(e)})
    boundaries = []
    for b in range(mesh.GetNBE()):
        f = mesh.GetBdrElementFaceIndex(b)
        attr = mesh.GetBdrAttribute(b)
        if 'attribute' in faces[f] and faces[f]['attribute'] != attr:
            raise CutMeshError(f'Source face {f} has conflicting boundary attributes')
        faces[f]['attribute'] = attr
        boundaries.append({'face': f, 'attribute': attr,
                           'vertices': tuple(mesh.GetBdrElementVertices(b)),
                           'geometry': mesh.GetBdrElementBaseGeometry(b)})
    return cells, faces, boundaries


def _orient_patches(faces, selected, dim, side_seeds, checked_vertices=None):
    """
    Orient manifold cut components by signed adjacency, without coordinates.
    """
    incidence = defaultdict(list)
    for f in sorted(selected):
        for ridge, direction in _ridges(faces[f]['vertices'], dim):
            incidence[ridge].append((f, direction))
    graph = defaultdict(list)
    for ridge, entries in incidence.items():
        if len(entries) > 2:
            raise CutMeshError(f'Branching cut at source entity {ridge}')
        if len(entries) == 2:
            (a, sa), (b, sb) = entries
            graph[a].append((b, -sa * sb))
            graph[b].append((a, -sa * sb))
    components, signs = {}, {}
    for seed in sorted(selected):
        if seed in signs:
            continue
        signs[seed], components[seed] = 1, seed
        pending = deque([seed])
        while pending:
            f = pending.popleft()
            for other, relative in graph[f]:
                sign = signs[f] * relative
                if other in signs:
                    if signs[other] != sign:
                        raise CutMeshError('Selected patch is nonorientable')
                else:
                    signs[other], components[other] = sign, seed
                    pending.append(other)
    flips = {}
    for f, e in (side_seeds or {}).items():
        if f not in selected or e not in faces[f]['cells']:
            raise CutMeshError(f'Side seed ({f}, {e}) is not incident to the cut')
        flip = faces[f]['cells'][e][1] * signs[f]
        component = components[f]
        if component in flips and flips[component] != flip:
            raise CutMeshError('Side seeds prescribe contradictory orientations')
        flips[component] = flip
    signs = {f: value * flips.get(components[f], 1) for f, value in signs.items()}
    at_vertex = defaultdict(set)
    for f in selected:
        for v in faces[f]['vertices']:
            at_vertex[v].add(f)
    for vertex, incident in at_vertex.items():
        if checked_vertices is not None and vertex not in checked_vertices:
            continue
        if len({components[f] for f in incident}) > 1:
            raise CutMeshError(f'Cut components touch at vertex {vertex}')
        if dim == 3:
            reached, pending = set(), [next(iter(incident))]
            while pending:
                f = pending.pop()
                if f in reached:
                    continue
                reached.add(f)
                pending.extend(other for other, _ in graph[f]
                               if other in incident and vertex in
                               set(faces[f]['vertices']) & set(faces[other]['vertices']))
            if reached != incident:
                raise CutMeshError(f'Nonmanifold cut vertex {vertex}')
    return components, signs, incidence


def _shared_perimeter(mesh, catalog, faces, selected, incidence, duplicate_ids):
    """
    Resolve front/exterior requests into vertices which must stay shared.
    """
    dim = mesh.Dimension()
    exterior = set()
    for face in faces.values():
        if len(face['cells']) == 1:
            exterior.update(ridge for ridge, _ in _ridges(face['vertices'], dim))
    perimeter = {ridge for ridge, entries in incidence.items() if len(entries) == 1}
    on_exterior = perimeter & exterior
    duplicated = set()
    for label in duplicate_ids:
        if dim == 2:
            if label not in catalog['vert2vert']:
                raise CutMeshError(f'Unknown exterior point label {label}')
            entities = {(int(catalog['vert2vert'][label]),)}
        else:
            if label not in catalog['line2edge']:
                raise CutMeshError(f'Unknown exterior edge label {label}')
            entities = {tuple(sorted(mesh.GetEdgeVertices(e)))
                        for e in catalog['line2edge'][label]}
        if not entities or not entities <= on_exterior:
            raise CutMeshError(f'Entity {label} is not an exterior cut perimeter')
        duplicated.update(entities)
    shared = {v for ridge in perimeter - duplicated for v in ridge}
    return shared, {'interior': sorted(perimeter - exterior),
                    'exterior_shared': sorted(on_exterior - duplicated),
                    'exterior_duplicate_requested': sorted(duplicated)}


def _vertex_sectors(mesh, cells, faces, selected, shared):
    """
    Split incident-cell stars only across cut faces.
    """
    incident = defaultdict(set)
    at_vertex = defaultdict(list)
    for e, cell in enumerate(cells):
        for v in cell['vertices']:
            incident[v].add(e)
    affected = {v for f in selected for v in faces[f]['vertices']}
    for f, face in faces.items():
        for v in face['vertices']:
            if v in affected:
                at_vertex[v].append(f)
    keys, sources, copies = {}, [], []
    for v in range(mesh.GetNV()):
        elements = sorted(incident[v])
        sectors = _UnionFind(elements)
        if v in affected and v not in shared:
            for f in at_vertex[v]:
                if f not in selected:
                    adjacent = list(faces[f]['cells'])
                    for other in adjacent[1:]:
                        sectors.join(adjacent[0], other)
        elif elements:
            for other in elements[1:]:
                sectors.join(elements[0], other)
        roots = sorted({sectors.find(e) for e in elements}) or [-1]
        if len(roots) > 2:
            raise CutMeshError(f'More than two sectors at source vertex {v}')
        vertices = {root: len(sources) + i for i, root in enumerate(roots)}
        copies.append(list(vertices.values()))
        sources.extend([v] * len(roots))
        for e in elements:
            keys[v, e] = vertices[sectors.find(e)]
    return keys, sources, copies


def _stream(dim, sdim, vertices, cells, boundaries):
    """
    Serialize local linear topology; nodal geometry is transferred separately.
    """
    lines = ['MFEM mesh v1.0', '', 'dimension', str(dim), '',
             'elements', str(len(cells))]
    for element in cells:
        lines.append(' '.join(map(str, (element['attribute'], element['geometry'],
                                        *element['vertices']))))
    lines.extend(('', 'boundary', str(len(boundaries))))
    for boundary in boundaries:
        lines.append(' '.join(map(str, (boundary['attribute'], boundary['geometry'],
                                        *boundary['vertices']))))
    lines.extend(('', 'vertices', str(len(vertices)), str(sdim)))
    lines.extend(' '.join(format(float(x), '.17g') for x in point) for point in vertices)
    return '\n'.join(lines) + '\n'


def _transfer_geometry(source, result, mfem):
    """
    Preserve geometry through unchanged reference-element numbering.
    """
    source_fes = source.GetNodalFESpace()
    if source_fes is None:
        return
    if source_fes.IsVariableOrder():
        raise CutMeshError('Variable-order geometry is not supported by this prototype')
    collection = mfem.FiniteElementCollection.New(source_fes.FEColl().Name())
    space_type = (mfem.ParFiniteElementSpace if hasattr(result, 'GetComm')
                  else mfem.FiniteElementSpace)
    space = space_type(result, collection, source_fes.GetVDim(),
                       source_fes.GetOrdering())
    result.SetNodalFESpace(space)
    source_dofs, result_dofs, values = mfem.intArray(), mfem.intArray(), mfem.Vector()
    for e in range(source.GetNE()):
        source_fes.GetElementVDofs(e, source_dofs)
        space.GetElementVDofs(e, result_dofs)
        source.GetNodes().GetSubVector(source_dofs, values)
        result.GetNodes().SetSubVector(result_dofs, values)
    # SetNodalFESpace borrows the collection/space. Retain their Python owners.
    result._cut_geometry_owners = (collection, space)


def _feature_lineage(source, result, catalog, keys, copies, cells):
    """
    Carry supplied original point/edge labels without recollecting them.
    """
    points = {int(label): copies[int(v)]
              for label, v in catalog.get('vert2vert', {}).items()}
    if source.Dimension() != 3:
        return {'points': points, 'edges': {}}
    output_edges = {tuple(sorted(result.GetEdgeVertices(e))): e
                    for e in range(result.GetNEdges())}
    incident = defaultdict(set)
    for e, cell in enumerate(cells):
        for v in cell['vertices']:
            incident[v].add(e)
    edges = {}
    for label, source_edges in catalog.get('line2edge', {}).items():
        records = []
        for edge in source_edges:
            a, b = source.GetEdgeVertices(edge)
            generated = {output_edges[tuple(sorted((keys[a, e], keys[b, e])))]
                         for e in incident[a] & incident[b]
                         if tuple(sorted((keys[a, e], keys[b, e]))) in output_edges}
            records.append({'source_edge': int(edge), 'edges': sorted(generated)})
        edges[int(label)] = records
    return {'points': points, 'edges': edges}


def cut_mesh(mesh, extended_connectivity, cut_ids,
             duplicate_exterior_perimeter_ids=(), *, side_seeds=None):
    """
    Return a new cut mesh and explicit source/paired-bank correspondence.

    Unlisted exterior intersections and all interior fronts stay shared.
    side_seeds maps a selected source face to its bank-0 incident element.
    """
    if hasattr(mesh, 'GetComm'):
        return _parallel_cut(mesh, extended_connectivity, cut_ids,
                             duplicate_exterior_perimeter_ids, side_seeds)
    import mfem.ser as mfem

    if mesh.Dimension() not in (2, 3):
        raise CutMeshError('Cutting requires a 2D or 3D mesh')
    if mesh.Nonconforming() or mesh.NURBSext is not None:
        raise CutMeshError('NC/NURBS topology is outside this prototype')
    if any(mesh.GetElementBaseGeometry(e) == mfem.Geometry.CUBE
           for e in range(mesh.GetNE())):
        raise CutMeshError('3D hexahedral cuts are outside the prototype scope')
    allowed = {mfem.Geometry.TRIANGLE, mfem.Geometry.SQUARE,
               mfem.Geometry.TETRAHEDRON}
    if any(mesh.GetElementBaseGeometry(e) not in allowed for e in range(mesh.GetNE())):
        raise CutMeshError('Unsupported source cell type')
    ids = set(map(int, cut_ids))
    duplicate_ids = set(map(int, duplicate_exterior_perimeter_ids))
    cells, faces, boundaries = _topology(mesh)
    available = {b['attribute'] for b in boundaries}
    if ids - available:
        raise CutMeshError(f'Unknown cut attributes: {sorted(ids - available)}')
    selected = {f for f, face in faces.items() if face.get('attribute') in ids}
    for f in selected:
        if len(faces[f]['cells']) != 2:
            raise CutMeshError(f'Cut face {f} is not an internal two-sided face')
    components, signs, incidence = _orient_patches(faces, selected, mesh.Dimension(),
                                                   side_seeds)
    shared, perimeter = _shared_perimeter(mesh, extended_connectivity, faces,
                                          selected, incidence, duplicate_ids)
    keys, vertex_sources, copies = _vertex_sectors(mesh, cells, faces, selected, shared)
    vertices = [np.array(mesh.GetVertexArray(v), copy=True) for v in vertex_sources]
    new_cells = [dict(cell, vertices=tuple(keys[v, e] for v in cell['vertices']))
                 for e, cell in enumerate(cells)]
    output_boundaries, boundary_sources = [], []
    for b, boundary in enumerate(boundaries):
        f = boundary['face']
        if f in selected:
            continue
        e = next(iter(faces[f]['cells']))
        output_boundaries.append(dict(boundary,
                                       vertices=tuple(keys[v, e] for v in boundary['vertices'])))
        boundary_sources.append(b)
    pairs = []
    attributes = {}
    next_attribute = max(available, default=0) + 1
    for identity in sorted({(components[f], faces[f]['attribute']) for f in selected}):
        attributes[identity] = [next_attribute, next_attribute + 1]
        next_attribute += 2
    for f in sorted(selected):
        face = faces[f]
        adjacent = sorted(face['cells'], key=lambda e: face['cells'][e][1] != signs[f])
        if face['cells'][adjacent[0]][1] == face['cells'][adjacent[1]][1]:
            raise CutMeshError(f'Inconsistent incident-cell orientation at cut face {f}')
        banks = [[keys[v, e] for v in face['vertices']] for e in adjacent]
        if sorted(banks[0]) == sorted(banks[1]):
            raise CutMeshError(f'Insufficient resolution at cut face {f}: shared perimeter '
                               'identifies both banks; refine the input explicitly')
        boundary_ids = []
        for bank, e in enumerate(adjacent):
            order = banks[bank][::face['cells'][e][1]]
            boundary_ids.append(len(output_boundaries))
            output_boundaries.append({'vertices': order,
                                      'attribute': attributes[components[f], face['attribute']][bank],
                                      'geometry': mesh.GetFaceGeometry(f)})
            boundary_sources.append(None)
        pairs.append({'source_face': f, 'source_attribute': face['attribute'],
                      'component': components[f], 'boundaries': boundary_ids,
                      'elements': adjacent,
                      'local_faces': [face['cells'][e][0] for e in adjacent],
                      'domain_attributes': [cells[e]['attribute'] for e in adjacent]})
    result = mfem.Mesh(io.StringIO(_stream(mesh.Dimension(), mesh.SpaceDimension(),
                                          vertices, new_cells, output_boundaries)),
                       1, 0, False)
    _transfer_geometry(mesh, result, mfem)
    for pair in pairs:
        orders = []
        for b in pair['boundaries']:
            f = result.GetBdrElementFaceIndex(b)
            if result.GetFaceElements(f)[1] >= 0:
                raise CutMeshError('Reconstructed bank is still an interior face')
            orders.append([vertex_sources[v] for v in result.GetBdrElementVertices(b)])
        pair['vertex_permutation'] = [orders[1].index(v) for v in orders[0]]
    correspondence = {
        'dimension': mesh.Dimension(), 'vertex_sources': vertex_sources,
        'vertex_copies': copies, 'element_sources': list(range(mesh.GetNE())),
        'boundary_sources': boundary_sources, 'paired_faces': pairs,
        'bank_attributes': [{'component': component, 'source_attribute': attr,
                             'attributes': bank_attrs}
                            for (component, attr), bank_attrs in attributes.items()],
        'perimeter': perimeter,
        'features': _feature_lineage(mesh, result, extended_connectivity, keys, copies, cells),
    }
    return result, correspondence


def _collective(comm, operation):
    """
    Finish local work coherently before entering the next communication phase.
    """
    value, error, failure = None, None, None
    try:
        value = operation()
    except Exception as exc:
        error = f'{type(exc).__name__}: {exc}'
        failure = exc
    errors = comm.allgather(error)
    if any(errors):
        rank = next(i for i, message in enumerate(errors) if message)
        raise CutMeshError(f'Rank {rank}: {errors[rank]}') from failure
    return value


def _exchange(comm, outgoing):
    """
    Exchange addressed interface records, never a global mesh collection.
    """
    return [entry for records in comm.alltoall(outgoing) for entry in records]


def _vertex_owners(mesh, vertex_ids):
    """
    Read rank membership using public GroupTopology serialization/accessors.
    """
    stream = io.StringIO()
    mesh.gtopo.Save(stream)
    rows = [line.strip() for line in stream.getvalue().splitlines()
            if line.strip() and not line.lstrip().startswith('#')]
    count = int(rows[1].split()[1])
    groups = [tuple(map(int, line.split()[1:])) for line in rows[2:2 + count]]
    owners = {v: (mesh.GetComm().rank,) for v in vertex_ids}
    for group in range(1, mesh.gtopo.NGroups()):
        for i in range(mesh.GroupNVertices(group)):
            owners[vertex_ids[mesh.GroupVertex(group, i)]] = groups[group]
    return owners


def _parallel_cut(mesh, catalog, cut_ids, duplicate_ids, side_seeds):
    """
    Cut a conforming ParMesh using interface/star exchanges and local streams.
    """
    import mfem.par as mfem
    from mpi4py import MPI

    comm = mesh.GetComm()
    rank = comm.rank
    ids, duplicate_ids = set(map(int, cut_ids)), set(map(int, duplicate_ids))

    def validate():
        if mesh.Dimension() not in (2, 3):
            raise CutMeshError('Cutting requires a 2D or 3D mesh')
        if mesh.Nonconforming() or mesh.NURBSext is not None:
            raise CutMeshError('NC/NURBS topology is outside this prototype')
        for e in range(mesh.GetNE()):
            geometry = mesh.GetElementBaseGeometry(e)
            if geometry == mfem.Geometry.CUBE:
                raise CutMeshError('3D hexahedral cuts are outside the prototype scope')
            if geometry not in (mfem.Geometry.TRIANGLE, mfem.Geometry.SQUARE,
                                mfem.Geometry.TETRAHEDRON):
                raise CutMeshError('Unsupported source cell type')
        if mesh.GetNodalFESpace() is not None and mesh.GetNodalFESpace().IsVariableOrder():
            raise CutMeshError('Variable-order geometry is outside this prototype')
        return _topology(mesh)

    cells, local_faces, boundaries = _collective(comm, validate)
    requests = comm.allgather((sorted(ids), sorted(duplicate_ids), side_seeds or {}))
    if any(request != requests[0] for request in requests):
        raise CutMeshError('Ranks disagree on the cut request')
    dim, sdim = mesh.Dimension(), mesh.SpaceDimension()
    arrays = []
    for method in (mesh.GetGlobalVertexIndices, mesh.GetGlobalElementIndices,
                   mesh.GetGlobalFaceIndices):
        array = mfem.intArray()
        method(array)
        arrays.append(list(array))
    vertex_ids, element_ids, face_ids = arrays
    owners = _vertex_owners(mesh, vertex_ids)
    local_vertices = set(vertex_ids)
    vertex_local = {v: i for i, v in enumerate(vertex_ids)}
    element_local = {e: i for i, e in enumerate(element_ids)}
    local_face_ids = set(face_ids)
    faces = {}
    for f, face in local_faces.items():
        vertices = tuple(vertex_ids[v] for v in face['vertices'])
        canonical = _canonical(vertices)
        relative = _sign(vertices, canonical)
        item = {'vertices': canonical,
                'cells': {element_ids[e]: (local, sign * relative)
                          for e, (local, sign) in face['cells'].items()},
                'cell_ranks': {element_ids[e]: rank for e in face['cells']},
                'cell_attributes': {element_ids[e]: cells[e]['attribute']
                                    for e in face['cells']}}
        if 'attribute' in face:
            item['attribute'] = face['attribute']
        faces[face_ids[f]] = item
    outgoing = [[] for _ in range(comm.size)]
    for i in range(mesh.GetNSharedFaces()):
        face = faces[face_ids[mesh.GetSharedFace(i)]]
        candidates = set.intersection(*(set(owners[v]) for v in face['vertices']))
        for other in candidates - {rank}:
            outgoing[other].append((face_ids[mesh.GetSharedFace(i)], face))
    received = _exchange(comm, outgoing)

    def merge_faces():
        for f, other in received:
            if f not in faces:
                continue
            face = faces[f]
            if face['vertices'] != other['vertices']:
                raise CutMeshError(f'Shared face ID {f} has inconsistent vertex identities')
            if 'attribute' in other:
                if 'attribute' in face and face['attribute'] != other['attribute']:
                    raise CutMeshError('Inconsistent shared-face attributes')
                face['attribute'] = other['attribute']
            for key in ('cells', 'cell_ranks', 'cell_attributes'):
                face[key].update(other[key])
        available = {face['attribute'] for face in faces.values() if 'attribute' in face}
        for f, face in faces.items():
            if face.get('attribute') in ids and len(face['cells']) != 2:
                raise CutMeshError(f'Cut face {f} is not internal/two-sided')
        return available

    available = set().union(*comm.allgather(_collective(comm, merge_faces)))
    if ids - available:
        raise CutMeshError(f'Unknown cut attributes: {sorted(ids - available)}')
    selected_local = {f for f, face in faces.items() if face.get('attribute') in ids}
    outgoing = [[] for _ in range(comm.size)]
    for f in selected_local:
        face = faces[f]
        targets = set().union(*(set(owners[v]) for v in face['vertices']))
        face['targets'] = sorted(targets)
        for other in targets - {rank}:
            outgoing[other].append((f, face))
    for f, face in _exchange(comm, outgoing):
        faces[f] = face
    selected = {f for f, face in faces.items() if face.get('attribute') in ids}
    components, signs, incidence = _collective(
        comm, lambda: _orient_patches(faces, selected, dim, None,
                                      checked_vertices=local_vertices))

    # Local patches overlap at shared source vertices. Reconcile component
    # seeds/orientations through these overlaps without gathering the sheet.
    while True:
        outgoing = [[] for _ in range(comm.size)]
        for f in selected:
            for other in faces[f]['targets']:
                if other != rank:
                    outgoing[other].append((f, components[f], signs[f]))
        received = _exchange(comm, outgoing)

        def reconcile():
            changed = False
            for f, root, sign in received:
                if f not in components:
                    continue
                current = components[f]
                if root == current and sign != signs[f]:
                    raise CutMeshError('Selected distributed patch is nonorientable')
                if root < current:
                    flip = sign * signs[f]
                    for g in list(components):
                        if components[g] == current:
                            components[g], signs[g] = root, signs[g] * flip
                    changed = True
            return changed

        changed = _collective(comm, reconcile)
        if not comm.allreduce(changed, op=MPI.LOR):
            break
    def local_seed_flips():
        seed_flips, found_seeds = {}, set()
        for f, e in (side_seeds or {}).items():
            if f in selected_local and e in faces[f]['cells']:
                found_seeds.add(f)
                component = components[f]
                flip = faces[f]['cells'][e][1] * signs[f]
                if component in seed_flips and seed_flips[component] != flip:
                    raise CutMeshError('Side seeds prescribe contradictory orientations')
                seed_flips[component] = flip
        return seed_flips, found_seeds

    seed_flips, found_seeds = _collective(comm, local_seed_flips)
    found = set().union(*comm.allgather(found_seeds))
    if found != set(side_seeds or {}):
        raise CutMeshError('A side seed is not incident to the selected cut')
    for flips in comm.allgather(seed_flips):
        for component, flip in flips.items():
            if component in seed_flips and seed_flips[component] != flip:
                raise CutMeshError('Side seeds prescribe contradictory orientations')
            seed_flips[component] = flip
    signs = {f: value * seed_flips.get(components[f], 1) for f, value in signs.items()}

    affected = local_vertices & {v for f in selected for v in faces[f]['vertices']}
    incident = defaultdict(set)
    at_vertex = defaultdict(list)
    for e, cell in enumerate(cells):
        for v in cell['vertices']:
            incident[vertex_ids[v]].add(element_ids[e])
    for f in local_face_ids:
        for v in faces[f]['vertices']:
            if v in affected:
                at_vertex[v].append(f)

    def requested_ridges():
        duplicated, found = set(), set()
        mapping = catalog.get('vert2vert' if dim == 2 else 'line2edge', {})
        for label in duplicate_ids & set(mapping):
            if dim == 2:
                entities = {(vertex_ids[mapping[label]],)}
            else:
                entities = {tuple(sorted(vertex_ids[v] for v in mesh.GetEdgeVertices(e)))
                            for e in mapping[label]}
            for entity in entities:
                if len(incidence.get(entity, [])) != 1:
                    raise CutMeshError(f'Entity {label} is not a cut perimeter')
            duplicated.update(entities)
            if entities:
                found.add(label)
        return duplicated, found

    duplicated, found = _collective(comm, requested_ridges)
    if set().union(*comm.allgather(found)) != duplicate_ids:
        raise CutMeshError('Unknown exterior perimeter label')
    stars = {}
    for v in affected:
        links, exterior = [], set()
        for f in at_vertex[v]:
            face = faces[f]
            if f not in selected and len(face['cells']) == 2:
                links.append(tuple(face['cells']))
            if len(face['cells']) == 1:
                exterior.update(ridge for ridge, _ in _ridges(face['vertices'], dim)
                                if v in ridge)
        stars[v] = {'cells': {e: rank for e in incident[v]}, 'links': links,
                    'exterior': exterior, 'duplicated': {edge for edge in duplicated if v in edge}}
    outgoing = [[] for _ in range(comm.size)]
    for v, star in stars.items():
        for other in owners[v]:
            if other != rank:
                outgoing[other].append((v, star))
    for v, star in _exchange(comm, outgoing):
        if v not in stars:
            stars[v] = {'cells': {}, 'links': [], 'exterior': set(), 'duplicated': set()}
        stars[v]['cells'].update(star['cells'])
        stars[v]['links'].extend(star['links'])
        stars[v]['exterior'].update(star['exterior'])
        stars[v]['duplicated'].update(star['duplicated'])
    perimeter = {ridge for ridge, entries in incidence.items() if len(entries) == 1}

    def sectors():
        keys, copies, vertex_sources, vertex_keys, vertex_ranks = {}, [], [], [], {}
        for local, v in enumerate(vertex_ids):
            if v in stars:
                star = stars[v]
                uf = _UnionFind(star['cells'])
                for first, second in star['links']:
                    if first not in star['cells'] or second not in star['cells']:
                        raise CutMeshError(f'Incomplete cell star for vertex {v}: '
                                           f'link {(first, second)}, cells {sorted(star["cells"])}')
                    uf.join(first, second)
                on_front = {edge for edge in perimeter if v in edge}
                for edge in star['duplicated']:
                    if edge not in star['exterior']:
                        raise CutMeshError('Duplication requested on an interior crack front')
                if on_front - star['duplicated']:
                    elements = sorted(star['cells'])
                    for other in elements[1:]:
                        uf.join(elements[0], other)
                roots = {e: uf.find(e) for e in star['cells']}
                if len(set(roots.values())) > 2:
                    raise CutMeshError('More than two sectors at a cut vertex')
                local_roots = sorted({roots[e] for e in incident[v]})
            else:
                roots = {e: -1 for e in incident[v]}
                local_roots = [-1]
            indices = []
            for root in local_roots:
                key = (v, root)
                index = len(vertex_sources)
                vertex_sources.append(local)
                vertex_keys.append(key)
                indices.append(index)
                vertex_ranks[key] = (tuple(sorted({stars[v]['cells'][e] for e, r in roots.items()
                                                   if r == root})) if v in stars else owners[v])
                for e in incident[v]:
                    if roots[e] == root:
                        keys[v, e] = index
            copies.append(indices)
        return keys, copies, vertex_sources, vertex_keys, vertex_ranks

    keys, copies, vertex_sources, vertex_keys, vertex_ranks = _collective(comm, sectors)
    vertices = [mesh.GetVertexArray(v).copy() for v in vertex_sources]
    output_cells = [dict(cell, vertices=[keys[vertex_ids[v], element_ids[e]]
                                         for v in cell['vertices']])
                    for e, cell in enumerate(cells)]
    identities = {(components[f], faces[f]['attribute']) for f in selected_local}
    identities = sorted(set().union(*comm.allgather(identities)))
    maximum = comm.allreduce(max(available, default=0), op=MPI.MAX)
    attributes = {identity: [maximum + 1 + 2*i, maximum + 2 + 2*i]
                  for i, identity in enumerate(identities)}

    def make_boundaries():
        output, sources, pairs = [], [], []
        for b, boundary in enumerate(boundaries):
            f = face_ids[boundary['face']]
            if f in selected:
                continue
            e = next(e for e in faces[f]['cells'] if e in element_local)
            output.append(dict(boundary, vertices=[keys[vertex_ids[v], e]
                                                    for v in boundary['vertices']]))
            sources.append(b)
        for f in sorted(selected_local):
            face = faces[f]
            adjacent = sorted(face['cells'], key=lambda e: face['cells'][e][1] != signs[f])
            pair = {'source_face': f, 'source_attribute': face['attribute'],
                    'component': components[f], 'elements': adjacent,
                    'element_ranks': [face['cell_ranks'][e] for e in adjacent],
                    'local_faces': [face['cells'][e][0] for e in adjacent],
                    'domain_attributes': [face['cell_attributes'][e] for e in adjacent],
                    'boundaries': [-1, -1]}
            for bank, e in enumerate(adjacent):
                if e not in element_local:
                    continue
                order = [keys[v, e] for v in face['vertices']][::face['cells'][e][1]]
                pair['boundaries'][bank] = len(output)
                output.append({'vertices': order,
                               'attribute': attributes[components[f], face['attribute']][bank],
                               'geometry': mfem.Geometry.SEGMENT if dim == 2
                               else mfem.Geometry.TRIANGLE})
                sources.append(None)
            if pair['boundaries'][0] >= 0 and pair['boundaries'][1] >= 0:
                a, b = (output[i]['vertices'] for i in pair['boundaries'])
                if sorted(a) == sorted(b):
                    raise CutMeshError('Insufficient resolution: both banks have the same vertices')
            pairs.append(pair)
        return output, sources, pairs

    output_boundaries, boundary_sources, pairs = _collective(comm, make_boundaries)
    # Confirm actual entity incidence among candidate ranks. Sharing is not
    # inferred merely from the intersection of vertex-owner lists.
    entities = {'vertices': {}, 'edges': {}, 'faces': {}}
    for i, key in enumerate(vertex_keys):
        entities['vertices'][(key,)] = [i]
    lookup = {key: i for i, key in enumerate(vertex_keys)}
    for e, cell in enumerate(cells):
        for edge in mesh.GetElementEdges(e)[0]:
            vv = [keys[vertex_ids[v], element_ids[e]] for v in mesh.GetEdgeVertices(edge)]
            order = sorted(vv, key=lambda v: vertex_keys[v])
            entities['edges'][tuple(vertex_keys[v] for v in order)] = order
        if dim == 3:
            for f in mesh.GetElementFaces(e)[0]:
                order_keys = _canonical([vertex_keys[keys[v, element_ids[e]]]
                                         for v in faces[face_ids[f]]['vertices']])
                entities['faces'][order_keys] = [lookup[key] for key in order_keys]
    memberships = {}
    outgoing = [[] for _ in range(comm.size)]
    for kind, records in entities.items():
        for key in records:
            candidates = set.intersection(*(set(vertex_ranks[v]) for v in key))
            memberships[kind, key] = {rank}
            for other in candidates - {rank}:
                outgoing[other].append((kind, key, rank))
    for kind, key, other in _exchange(comm, outgoing):
        if key in entities[kind]:
            memberships[kind, key].add(other)
    groups = defaultdict(lambda: {'vertices': [], 'edges': [], 'faces': []})
    for (kind, key), ranks in memberships.items():
        if len(ranks) > 1:
            groups[tuple(sorted(ranks))][kind].append((key, entities[kind][key]))
    text = _stream(dim, sdim, vertices, output_cells, output_boundaries).replace(
        'MFEM mesh v1.0', 'MFEM mesh v1.2', 1)
    lines = [text, 'mfem_serial_mesh_end', 'communication_groups',
             f'number_of_groups {len(groups) + 1}', f'1 {rank}']
    for ranks in sorted(groups):
        lines.append(' '.join(map(str, (len(ranks), *ranks))))
    kinds = ('vertices', 'edges', 'faces')[:dim]
    for kind in kinds:
        lines.append(f'total_shared_{kind} {sum(len(g[kind]) for g in groups.values())}')
    for ranks in sorted(groups):
        for kind in kinds:
            records = sorted(groups[ranks][kind])
            lines.append(f'shared_{kind} {len(records)}')
            for _, order in records:
                prefix = [mfem.Geometry.TRIANGLE] if kind == 'faces' else []
                lines.append(' '.join(map(str, (*prefix, *order))))
    lines.append('mfem_mesh_end')
    result = mfem.ParMesh(comm, io.StringIO('\n'.join(lines) + '\n'), False, 1, False)
    _transfer_geometry(mesh, result, mfem)
    outgoing = [[] for _ in range(comm.size)]
    for pair in pairs:
        for bank, b in enumerate(pair['boundaries']):
            if b >= 0:
                order = [vertex_ids[vertex_sources[v]] for v in result.GetBdrElementVertices(b)]
                for other in set(pair['element_ranks']) - {rank}:
                    outgoing[other].append((pair['source_face'], bank, b, order))
                pair.setdefault('orders', {})[bank] = order
    pair_by_face = {pair['source_face']: pair for pair in pairs}
    for f, bank, b, order in _exchange(comm, outgoing):
        pair_by_face[f]['boundaries'][bank] = b
        pair_by_face[f].setdefault('orders', {})[bank] = order
    for pair in pairs:
        order = pair.pop('orders')
        pair['vertex_permutation'] = [order[1].index(v) for v in order[0]]
        pair['owner_rank'] = min(pair['element_ranks'])

    def validate_banks():
        shared_faces = {result.GetSharedFace(i) for i in range(result.GetNSharedFaces())}
        for pair in pairs:
            for bank, b in enumerate(pair['boundaries']):
                if pair['element_ranks'][bank] == rank:
                    f = result.GetBdrElementFaceIndex(b)
                    if f in shared_faces or result.GetFaceElements(f)[1] >= 0:
                        raise CutMeshError('Insufficient resolution: a bank remains connected')
    _collective(comm, validate_banks)
    correspondence = {
        'dimension': dim, 'source_vertex_global_ids': vertex_ids,
        'vertex_sources': vertex_sources, 'vertex_copies': copies,
        'vertex_keys': vertex_keys, 'element_sources': element_ids,
        'boundary_sources': boundary_sources, 'paired_faces': pairs,
        'bank_attributes': [{'component': component, 'source_attribute': attr,
                             'attributes': attrs}
                            for (component, attr), attrs in attributes.items()],
        'features': _feature_lineage(mesh, result, catalog,
                                     {(v, e): keys[vertex_ids[v], element_ids[e]]
                                      for e, cell in enumerate(cells) for v in cell['vertices']},
                                     copies, cells),
    }
    return result, correspondence


def main():
    """
    Cut a serial mesh or rank-local parallel input and save correspondence.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mesh', type=Path)
    parser.add_argument('--cut', type=int, nargs='*', default=[])
    parser.add_argument('--duplicate-exterior', type=int, nargs='*', default=[])
    parser.add_argument('--parallel', action='store_true',
                        help='Read rank-local ParMesh files; use {rank:06d} in paths')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    import petram.mfem_config as config
    config.use_parallel = args.parallel
    if args.parallel:
        import mfem.par as mfem
        from mpi4py import MPI
        comm = MPI.COMM_WORLD
        if comm.size > 1 and any('{rank' not in str(p) for p in (args.mesh, args.output)):
            raise CutMeshError('MPI input/output paths must contain {rank:06d}')
        input_path = Path(str(args.mesh).format(rank=comm.rank))
        output_path = Path(str(args.output).format(rank=comm.rank))
        text = _collective(comm, input_path.read_text)
        source = mfem.ParMesh(comm, io.StringIO(text), False, 1, False)
    else:
        import mfem.ser as mfem
        output_path = args.output
        source = mfem.Mesh(str(args.mesh), 1, 1, True)
    from petram.mesh.mesh_utils import get_extended_connectivity

    get_extended_connectivity(source)
    result, correspondence = cut_mesh(source, source.extended_connectivity,
                                       args.cut, args.duplicate_exterior)

    def save():
        printer = result.ParPrint if args.parallel else result.Print
        printer(str(output_path), 17)
        # Preserve the rank suffix rather than replacing it in parallel.
        sidecar = (Path(str(output_path) + '.json') if args.parallel
                   else output_path.with_suffix('.json'))
        sidecar.write_text(json.dumps(correspondence, indent=2) + '\n')
    if args.parallel:
        _collective(comm, save)
    else:
        save()
    print(json.dumps({'mesh': str(output_path), 'elements': result.GetNE(),
                      'vertices': result.GetNV(), 'paired_faces': len(correspondence['paired_faces']),
                      'bank_attributes': correspondence['bank_attributes']}))


if __name__ == '__main__':
    main()
