import math
import numpy as np
import pyx.numpyx as npx
import pyx.numpyx_geo as geo
from pyx.numpyx_geo import Mesh
from pyx.mat.transform import Node3D
import struct
import json
from pyx.collectionsx import flatten#, Map
import copy
import pyx.mat.mat as mat
import pyx.rex as rex
from pyx.generic.node import Node
import pyx.generic.generic as generic
from pyx.ave.anim2 import PropertyTweener
from collections import defaultdict
from pathlib import Path
import shutil
from pyx.gamepy.material import Material

#MESH INDICES

def fan_triangulate(indices):	#indices is a face
	return [[indices[0], indices[i], indices[i+1]] for i in range(1, len(indices) - 1)]

def triangles(indices):	#indices is a collection of faces
	return [triangle for x in indices for triangle in fan_triangulate(x)]

def quad_strip(count, start1=0, start2=None, closed=False):
	if count < 2:
		raise ValueError("count must be at least 2")

	start2 = start1 + count if start2 is None else start2

	return [
		[
			start1 + i,
			start1 + (i + 1) % count,
			start2 + (i + 1) % count,
			start2 + i
		]
		for i in range(count if closed else count - 1)
	]

def triangle_fan(count, start=0, apex=None, closed=True):
	if count < 2:
		raise ValueError("count must be at least 2")

	apex = start + count if apex is None else apex

	return [
		[start + i, start + (i + 1) % count, apex]
		for i in range(count if closed else count - 1)
	]

def triangle_strip(count, start1=0, start2=None, closed=False):
	return triangles(quad_strip(count, start1, start2, closed))


"""Buffer
	└── BufferView
		├── Accessor
		├── Accessor
		└── Accessor"""

class Buffer(Node):

	def __init__(self, uri=None):
		super().__init__()
		self.uri = uri

	def append(self, data, target=None):
		if isinstance(data, BufferView):
			view = data
			view.byte_offset = len(self.bytes)
			super().append(view)
		else:
			view = BufferView(data, len(self.bytes), target)
			super().append(view)

		return view

	@property
	def bytes(self):
		return b"".join(x.bytes for x in self.children)

	def gltf(self):
		return {
			"byteLength": len(self.bytes),
			**({"uri": self.uri} if self.uri is not None else {})
		}




class BufferView(Node):
	ARRAY_BUFFER = 34962	#vertex data (positions, normals, tangents, UVs, colors, joints, weights etc.)
	ELEMENT_ARRAY_BUFFER = 34963	#index data (faces, triangles)	

	def __init__(self, bytes, byte_offset=0, target=None):
		super().__init__()
		self.bytes = bytes
		self.byte_offset = byte_offset
		self.target = target

	def append(self, component_type, type, byte_offset=0, normalized=False):
		accessor = Accessor(component_type, type, byte_offset, normalized)
		super().append(accessor)
		return accessor

	def gltf(self):
		return {
			"buffer": self.parent.sibling_index,
			"byteOffset": self.byte_offset,
			"byteLength": len(self.bytes),
			**(
				{"target": self.target}
				if self.target is not None
				else {}
			)
		}

class Accessor(Node):
	COMPONENT_SIZE = {
		5120: 1,	# BYTE
		5121: 1,	# UNSIGNED_BYTE
		5122: 2,	# SHORT
		5123: 2,	# UNSIGNED_SHORT
		5125: 4,	# UNSIGNED_INT
		5126: 4		# FLOAT
	}

	TYPE_SIZE = {
		"SCALAR": 1,
		"VEC2": 2,
		"VEC3": 3,
		"VEC4": 4,
		"MAT2": 4,
		"MAT3": 9,
		"MAT4": 16
	}

	def __init__(self, component_type, type, byte_offset=0, normalized=False, min=None, max=None):
		super().__init__()
		self.component_type = component_type	# Data type of each component (e.g. FLOAT, UNSIGNED_SHORT).
		self.type = type						# Number and arrangement of components (e.g. SCALAR, VEC2, VEC3, VEC4, MAT4).
		self.byte_offset = byte_offset			# Offset in bytes from the beginning of the buffer view.
		self.normalized = normalized			# Whether integer values should be normalized to the [0, 1] or [-1, 1] range.
		self.min = min							# Minimum value of the accessor's elements, per component.
		self.max = max							# Maximum value of the accessor's elements, per component.

	@property
	def size(self): return self.COMPONENT_SIZE[self.component_type] * self.TYPE_SIZE[self.type]

	@property
	def count(self): return (len(self.parent.bytes) - self.byte_offset) // self.size

	def gltf(self):
		return {
			"bufferView": self.parent.sibling_index,
			"byteOffset": self.byte_offset,
			"componentType": self.component_type,
			"count": self.count,
			"type": self.type,
			**(
				{"normalized": True}
				if self.normalized
				else {}
			),
			**({'min': self.min} if self.min is not None else {}),
			**({'max': self.max} if self.max is not None else {})
		}



def inverse_bind_matrices(skin):
	mesh_global_TRS = skin.joints[0].parent.children[0].global_TRS
	
	result = [
		(joint.inv_global_TRS @ mesh_global_TRS).T
		for joint in skin.joints
	]

	#print(result)

	return result



class GLB:
	def __init__(self):
		self.buffers = Node(children=[Buffer()])

		self.resources = {
			'scenes': [{"nodes":[0]}],
			'nodes': [],
			'meshes': [],
			'skins': [],
			'materials': [],
			'textures': [],
			'images': [],
			'samplers': [{
				'magFilter': 9729,
				'minFilter': 9987,
				'wrapS': 10497,
				'wrapT': 10497
			}],
			'animations': []
		}
		
		self.scene = None

	@property
	def buffer(self): return self.buffers.children[0]

	def add_buffer(self, uri=None):
		buffer = Buffer(uri)
		self.buffers.append(buffer)

	def bin(self):
		data = bytes(self.buffers.children[0].bytes)
		return data + b"\x00" * (-len(data) % 4)

	def add_node(self, node):
		result = { 'name': f'Node ({node.index})', 'children': [x.index for x in node.children], 'translation': node.position.tolist(), 'rotation': node.rotation.tolist(), 'scale': node.scale.tolist() }
		if hasattr(node, 'attrib'):
			for k in ['mesh', 'skin']:
				if k in node.attrib:
					result[k] = node.attrib[k].index	
		self.resources['nodes'].append(result)

	def add_mesh(self, mesh):
	
		result = GLBElement(self.buffer, mode=4)
	
		result.add('attributes/POSITION', mesh.vertices, 5126, 'VEC3')
		result.add('indices', triangles(mesh.indices), 5125, 'SCALAR', 34963)
	
		if len(mesh.uvs) > 0:
			result.add('attributes/TEXCOORD_0', mesh.uvs, 5126, 'VEC2')
	
		if getattr(mesh, 'joints', None):
			result.add('attributes/JOINTS_0', mesh.joints, 5123, 'VEC4')
	
		if getattr(mesh, 'weights', None):
			result.add('attributes/WEIGHTS_0', mesh.weights, 5126, 'VEC4')
	
		if getattr(mesh, 'material', None):
			result['material'] = self.add_material(mesh.material)
	
		self.resources['meshes'].append({
			'primitives': [result]
		})

	def add_skin(self, skin):
		
		# Hierarchy:
		# Parent node
		# ├── Mesh node (attrib: mesh, skin) - must be the first child
		# └── Joint 0
		#     └── Joint 1
		#         └── Joint 2
		
		mesh = skin.joints[0].parent
	
		result = GLBElement(self.buffer, joints=[x.index for x in skin.joints])
	
		matrices = inverse_bind_matrices(skin)
	
		self.resources['skins'].append(
			result.add('inverseBindMatrices', matrices, 5126, 'MAT4')
		)
	


	"""def add_animation(self, animations, fps=30, interpolation='LINEAR', name='Animation'):
		property_map = {
			'position': ('translation', 'VEC3', 3),
			'translation': ('translation', 'VEC3', 3),
			'scale': ('scale', 'VEC3', 3),
			'rotation': ('rotation', 'VEC4', 4),
		}
	
		animations = [a for a in animations if isinstance(a, PropertyTweener)]
	
		if not animations:
			return None
	
		if interpolation not in ('LINEAR', 'STEP', 'CUBICSPLINE'):
			raise ValueError('Invalid interpolation.')
	
		origin = min(a.start_time for a in animations)
		samplers, channels = [], []
	
		for animation in animations:
			target = animation.target
			property = animation.property
	
			if property not in property_map:
				raise ValueError(f'Unsupported property: {property}')
	
			if target.index is None:
				raise ValueError('Animation target has no GLB node index.')
	
			path, value_type, dimensions = property_map[property]
	
			count = max(1, int(np.ceil(animation.duration * fps)))
			local_times = (
				np.linspace(0, animation.duration, count + 1)
				if animation.duration > 0 else np.array([0.0])
			)
			times = np.asarray(local_times + animation.start_time - origin, dtype='<f4')
	
			start = animation.start
			if start is None:
				start = generic.get(target, property)
	
			start = np.asarray(start, dtype=float)
			end = np.asarray(animation.end, dtype=float)
	
			if start.shape != (dimensions,) or end.shape != (dimensions,):
				raise ValueError(f'{property} must have {dimensions} components.')
	
			values = []
	
			for t in local_times:
				progress = 1.0 if animation.duration == 0 else np.clip(t / animation.duration, 0, 1)
				progress = animation.ease(progress)
	
				value = (
					animation.value_function(progress)
					if animation.value_function else npx.lerp(start, end, progress)
				)
	
				value = np.asarray(value, dtype=float)
	
				if property == 'rotation':
					value = npx.normalize(value)
	
				values.append(value)
	
			values = np.asarray(values)
	
			if property == 'rotation':
				for i in range(1, len(values)):
					if np.dot(values[i - 1], values[i]) < 0:
						values[i] *= -1
	
			padding = -len(self.buffer.bytes) % 4
			if padding:
				self.buffer.append(b'\x00' * padding)
	
			view = self.buffer.append(times.tobytes())
			view.append(5126, 'SCALAR')
	
			accessors = self.gltf()['accessors']
			input_index = len(accessors) - 1
			accessors[input_index]['min'] = [float(times.min())]
			accessors[input_index]['max'] = [float(times.max())]
	
			if interpolation == 'CUBICSPLINE':
				tangents = (
					np.gradient(values, times, axis=0)
					if len(times) > 1 else np.zeros_like(values)
				)
				output = np.stack([tangents, values, tangents], axis=1).reshape(-1, dimensions)
			else:
				output = values
	
			output = np.asarray(output, dtype='<f4')
	
			padding = -len(self.buffer.bytes) % 4
			if padding:
				self.buffer.append(b'\x00' * padding)
	
			view = self.buffer.append(output.tobytes())
			view.append(5126, value_type)
	
			output_index = len(self.gltf()['accessors']) - 1
	
			sampler_index = len(samplers)
			samplers.append({
				'input': input_index,
				'output': output_index,
				'interpolation': interpolation
			})
	
			channels.append({
				'sampler': sampler_index,
				'target': {
					'node': target.index,
					'path': path
				}
			})
	
		result = {
			'name': name,
			'samplers': samplers,
			'channels': channels
		}
	
		self.resources['animations'].append(result)
		return result"""

	def add_animation(self, animations, fps=30, interpolation='LINEAR', name='Animation'):
		property_map = {
			'position': ('translation', 'VEC3', 3),
			'translation': ('translation', 'VEC3', 3),
			'scale': ('scale', 'VEC3', 3),
			'rotation': ('rotation', 'VEC4', 4),
		}
	
		animations = [a for a in animations if isinstance(a, PropertyTweener)]
	
		if not animations:
			return None
	
		if interpolation not in ('LINEAR', 'STEP', 'CUBICSPLINE'):
			raise ValueError('Invalid interpolation.')
	
		samplers, channels = [], []
	
		for animation in animations:
			target = animation.target
			property = animation.property
	
			if property not in property_map:
				raise ValueError(f'Unsupported property: {property}')
	
			if target.index is None:
				raise ValueError('Animation target has no GLB node index.')
	
			path, value_type, dimensions = property_map[property]
	
			keyframes = animation.bake(fps)
	
			times = np.asarray([k['time'] for k in keyframes], dtype='<f4')
			values = np.asarray([k['value'] for k in keyframes], dtype=float)
	
			if values.shape != (len(times), dimensions):
				raise ValueError(f'{property} must have {dimensions} components.')
	
			if property == 'rotation':
				for i in range(1, len(values)):
					if np.dot(values[i - 1], values[i]) < 0:
						values[i] *= -1
	
			padding = -len(self.buffer.bytes) % 4
			if padding:
				self.buffer.append(b'\x00' * padding)
	
			view = self.buffer.append(times.tobytes())
			view.append(5126, 'SCALAR')
	
			accessors = self.gltf()['accessors']
			input_index = len(accessors) - 1
			accessors[input_index]['min'] = [float(times.min())]
			accessors[input_index]['max'] = [float(times.max())]
	
			if interpolation == 'CUBICSPLINE':
				tangents = (
					np.gradient(values, times, axis=0)
					if len(times) > 1 else np.zeros_like(values)
				)
				output = np.stack([tangents, values, tangents], axis=1).reshape(-1, dimensions)
			else:
				output = values
	
			output = np.asarray(output, dtype='<f4')
	
			padding = -len(self.buffer.bytes) % 4
			if padding:
				self.buffer.append(b'\x00' * padding)
	
			view = self.buffer.append(output.tobytes())
			view.append(5126, value_type)
	
			output_index = len(self.gltf()['accessors']) - 1
	
			sampler_index = len(samplers)
			samplers.append({
				'input': input_index,
				'output': output_index,
				'interpolation': interpolation
			})
	
			channels.append({
				'sampler': sampler_index,
				'target': {
					'node': target.index,
					'path': path
				}
			})
	
		result = {
			'name': name,
			'samplers': samplers,
			'channels': channels
		}
	
		self.resources['animations'].append(result)
		return result


	def add_material(self, material):
		if not isinstance(material, Material):
			raise TypeError("Expected Material")
	
		if not hasattr(self, '_materials'):
			self._materials = {}
	
		key = id(material)
	
		if key in self._materials:
			return self._materials[key]
	
		albedo = (list(material.albedo) + [1.0])[:4]
	
		pbr = {
			'baseColorFactor': albedo,
			'metallicFactor': material.metallic,
			'roughnessFactor': material.roughness
		}
	
		if material.albedo_texture:
			pbr['baseColorTexture'] = {'path': str(material.albedo_texture)}
	
		if material.metallic_roughness_texture:
			pbr['metallicRoughnessTexture'] = {'path': str(material.metallic_roughness_texture)}
	
		result = {
			'name': material.name,
			'pbrMetallicRoughness': pbr
		}
	
		if material.normal_texture:
			result['normalTexture'] = {'path': str(material.normal_texture)}
	
		if material.ao_texture:
			result['occlusionTexture'] = {'path': str(material.ao_texture)}
	
		index = len(self.resources['materials'])
		self.resources['materials'].append(result)
		self._materials[key] = index
	
		return index

	def add_texture(self, path, glb):
		if not hasattr(self, '_textures'):
			self._textures = {}
	
		path = Path(path).resolve()
		key = str(path)
	
		if key in self._textures:
			return self._textures[key]
	
		image_index = len(self.resources['images'])
		texture_index = len(self.resources['textures'])
	
		if glb:
			data = path.read_bytes()
	
			padding = (-len(self.buffer.bytes)) % 4
			if padding:
				self.buffer.append(b'\0' * padding)
	
			view = self.buffer.append(data)
	
			self.resources['images'].append({
				'bufferView': self.buffer.children.index(view),
				'mimeType': {
					'.png': 'image/png',
					'.jpg': 'image/jpeg',
					'.jpeg': 'image/jpeg'
				}[path.suffix.lower()]
			})
	
		else:
			folder = self.export_folder / 'textures'
			folder.mkdir(parents=True, exist_ok=True)
	
			destination = folder / path.name
			if not destination.exists():
				shutil.copy2(path, destination)
	
			self.resources['images'].append({
				'uri': f'textures/{path.name}'
			})
	
		self.resources['textures'].append({
			'source': image_index,
			'sampler': 0
		})
	
		self._textures[key] = texture_index
		return texture_index
	
	def export_resources(self, glb):
		resources = copy.deepcopy(self.resources)
		textures = {}
	
		def add_texture(path):
			path = Path(path).resolve()
			key = str(path)
	
			if key in textures:
				return textures[key]
	
			image_index = len(resources['images'])
			texture_index = len(resources['textures'])
	
			if glb:
				data = path.read_bytes()
	
				padding = (-len(self.buffer.bytes)) % 4
				if padding:
					self.buffer.append(b'\0' * padding)
	
				view = self.buffer.append(data)
	
				resources['images'].append({
					'bufferView': self.buffer.children.index(view),
					'mimeType': {
						'.png': 'image/png',
						'.jpg': 'image/jpeg',
						'.jpeg': 'image/jpeg'
					}[path.suffix.lower()]
				})
			else:
				folder = self.export_folder / 'textures'
				folder.mkdir(parents=True, exist_ok=True)
	
				destination = folder / path.name
				if not destination.exists():
					shutil.copy2(path, destination)
	
				resources['images'].append({
					'uri': f'textures/{path.name}'
				})
	
			resources['textures'].append({
				'source': image_index,
				'sampler': 0
			})
	
			textures[key] = texture_index
			return texture_index
	
		def resolve(target):
			if 'path' in target:
				target['index'] = add_texture(target.pop('path'))
	
		for material in resources['materials']:
			pbr = material['pbrMetallicRoughness']
	
			for key in ('baseColorTexture', 'metallicRoughnessTexture'):
				if key in pbr:
					resolve(pbr[key])
	
			for key in ('normalTexture', 'occlusionTexture'):
				if key in material:
					resolve(material[key])
	
		return resources
	
	def gltf(self, resources=None):
		resources = resources or copy.deepcopy(self.resources)
	
		result = {
			'asset': {'version': '2.0'},
			'scene': 0,
			**resources,
			'buffers': [],
			'bufferViews': [],
			'accessors': []
		}
	
		for x in self.buffers.descendants:
			key = {
				'Buffer': 'buffers',
				'BufferView': 'bufferViews',
				'Accessor': 'accessors'
			}[x.__class__.__name__]
	
			result[key].append(x.gltf())
	
		return result
	
	def export(self, filename):
		filename = Path(filename)
	
		match filename.suffix.lower():
			case '.gltf':
				self.save_gltf(filename)
			case '.glb':
				self.save_glb(filename)
			case _:
				raise ValueError("Expected .glb or .gltf")
	
	
	def save_gltf(self, filename):
		filename = Path(filename)
	
		folder = filename.parent / filename.stem
		folder.mkdir(parents=True, exist_ok=True)
	
		filename = folder / filename.name
		self.export_folder = folder
	
		resources = self.export_resources(False)
		json_chunk = self.gltf(resources)
		bin_data = self.bin()
	
		bin_filename = filename.with_suffix('.bin')
		json_chunk['buffers'][0]['uri'] = bin_filename.name
	
		with open(bin_filename, 'wb') as f:
			f.write(bin_data)
	
		with open(filename, 'w', encoding='utf-8') as f:
			json.dump(json_chunk, f, separators=(',', ':'))
	
		print("Saved", filename)
	
	
	def save_glb(self, filename):
		filename = Path(filename)
		filename.parent.mkdir(parents=True, exist_ok=True)
	
		self.export_folder = filename.parent
	
		resources = self.export_resources(True)
		json_chunk = self.gltf(resources)
		bin_data = self.bin()
	
		json_chunk['buffers'][0].pop('uri', None)
	
		json_data = json.dumps(
			json_chunk, separators=(',', ':')
		).encode('utf-8')
	
		json_data += b' ' * (-len(json_data) % 4)
	
		total_length = 12 + 8 + len(json_data) + 8 + len(bin_data)
	
		with open(filename, 'wb') as f:
			f.write(struct.pack('<III', 0x46546C67, 2, total_length))
			f.write(struct.pack('<I4s', len(json_data), b'JSON'))
			f.write(json_data)
			f.write(struct.pack('<I4s', len(bin_data), b'BIN\0'))
			f.write(bin_data)
	
		print("Saved", filename)


GLTF_DTYPES = {
	5121: "<u1",
	5123: "<u2",
	5125: "<u4",
	5126: "<f4"
}

class GLBElement(dict):
	def __init__(self, buffer, **kwargs):
		super().__init__(**kwargs)
		self.buffer = buffer

	def add(self, path, data, component_type, type, target=34962):
		data = np.asarray(data, dtype=GLTF_DTYPES[component_type])
		self.buffer.append(data.tobytes(), target).append(component_type, type)
		generic.set(self, path, len(self.buffer.children) - 1)
		return self



def to_glb(root):

	result = {'node': [], 'mesh': [], 'skin': []}

	for node in [root, *root.descendants]:
		if all(node is not x for x in result['node']):
			node.index = len(result['node'])
			result['node'].append(node)

			if hasattr(node, 'attrib'):
				for key in ('mesh', 'skin'):
					obj = node.attrib.get(key)

					if obj is not None and all(obj is not x for x in result[key]):
						obj.index = len(result[key])
						result[key].append(obj)

	glb = GLB()

	for key, items in result.items():
		for item in items:
			getattr(glb, f'add_{key}')(item)

	return glb

class Skin():
	def __init__(self, joints=None):
		self.joints = [] if joints is None else joints	# list[ list[Node2D or Node3D] ]

def skinned_mesh(mesh, skin):
	parent = Node3D()
	mesh_node = Node3D().set(mesh=mesh, skin=skin)
	parent.extend([mesh_node, skin.joints[0]])
	return parent




#MESHING

def uv_sphere(radius=1.0, stacks=16, slices=32, center=np.zeros(3)):
	v = []
	uv = []
	for theta in npx.subdivide(0.0, math.pi, stacks):
		for phi in npx.subdivide(0.0, math.pi * 2.0, slices):
			v.append(npx.spherical_to_cartesian(radius, theta, phi) + center)
			uv.append(np.array([phi / (math.pi * 2), theta / math.pi]))
	return geo.Mesh(v, geo.enlongated_faces(*([slices] * stacks)), uv)

def generate_rings(polyline, ring_radius=1.0, ring_segments=16):
	"""
	polyline: (N,3) numpy array of 3D points
	ring_radius: radius of the cross-sectional ring
	ring_segments: number of points in each ring

	returns: list of numpy arrays shaped (ring_segments, 3)
	"""
	polyline = np.asarray(polyline)
	n = len(polyline)

	rings = []

	# Precompute tangents
	if np.allclose(polyline[0], polyline[-1], atol=1e-6):	#snap end points
		tangents = geo.polyline.tangents(polyline[:-1], closed=True)
		tangents.append(tangents[0])
		#print(tangents)
	else:
		tangents = geo.polyline.tangents(polyline, closed=False)

	# Build rings
	prev_normal = None

	for i in range(n):
		t = tangents[i]

		# Find a stable normal vector perpendicular to tangent
		if prev_normal is None:
			# pick any vector not parallel to t
			tmp = np.array([1, 0, 0])
			if abs(np.dot(tmp, t)) > 0.9:
				tmp = np.array([0, 1, 0])
			normal = npx.normalize(np.cross(t, tmp))
		else:
			# make normal smooth by projecting previous one onto plane ⟂ t
			normal = prev_normal - t * np.dot(prev_normal, t)
			normal = npx.normalize(normal)

			# If degenerate, choose a new one
			if np.linalg.norm(normal) < 1e-6:
				tmp = np.array([1, 0, 0])
				if abs(np.dot(tmp, t)) > 0.9:
					tmp = np.array([0, 1, 0])
				normal = npx.normalize(np.cross(t, tmp))

		# Binormal
		binormal = npx.normalize(np.cross(t, normal))

		# Create the ring (circle)
		ring = []
		for k in range(ring_segments):
			angle = 2.0 * np.pi * k / ring_segments
			offset = (normal * np.cos(angle) + binormal * np.sin(angle)) * ring_radius
			ring.append(polyline[i] + offset)
		ring = np.array(ring)

		rings.append(ring)
		prev_normal = normal

	return rings

def tube(polyline, ring_radius=1.0, ring_segments=16):
	rings = generate_rings(polyline, ring_radius=ring_radius, ring_segments=ring_segments)
	result = geo.Mesh()
	for x in rings:
		result.vertices.extend(x)
	primitives = [len(rings[0])] * len(rings)
	result.faces = geo.enlongated_faces(*primitives)
	return result

def torus(n, r=1.0, ring_radius=.25):
	polyline = [np.array([x[0], 0.0, x[1]]) for x in npx.on_arc(n, start=0.0, size=math.pi * 2)]
	#print(polyline)
	return tube(polyline, ring_radius=ring_radius, ring_segments=n)

def grid_triangulation(cell_count, closed=[False, False]):
	cell_count = cell_count.astype(int)
	def dt(index):
		return fan_triangulate([
			npx.column_major_order(cell_count, np.array([index[0], index[1]])),
			npx.column_major_order(cell_count, np.array([index[0], index[1] + 1])),
			npx.column_major_order(cell_count, np.array([index[0] + 1, index[1] + 1])),
			npx.column_major_order(cell_count, np.array([index[0] + 1, index[1]]))
			])
	shape = [cell_count[i] - (0 if closed[i] else 1) for i in range(2)]
	return flatten(np.fromfunction(lambda *index: dt(index), shape), 2)

def plane(offset=np.zeros(2), cell_size=np.ones(2), cell_count=np.ones(2) * 10):
	#vertices = flatten(Map([0, 0, 0], stop=[cell_count[0], 1, cell_count[1]], step=None, func=lambda *index: np.array(index)), 2)
	vertices = [np.array([x.min[0], 0, x.min[1]]) for x in npx.grid(offset=offset, cell_size=cell_size).cells(stop=cell_count)]
	uvs = [x[[0, 2]] / (cell_size * cell_count) for x in vertices]
	#print(uvs)
	triangles = grid_triangulation(cell_count, closed=[False, False])
	#print(triangles)
	return Mesh(vertices, triangles, uvs)

def cube(position, size, pivot=np.ones(3) * 0.5):

	o = position - size * pivot

	vertices = []

	for i in range(8):
		x = (i >> 0) & 1
		y = (i >> 1) & 1
		z = (i >> 2) & 1

		vertices.append(o + size * np.array([x, y, z]))

	faces = [
		[0, 1, 3, 2],  # z = 0
		[4, 5, 7, 6],  # z = 1
		[0, 1, 5, 4],  # y = 0
		[2, 3, 7, 6],  # y = 1
		[0, 2, 6, 4],  # x = 0
		[1, 3, 7, 5],  # x = 1
	]

	return Mesh(vertices, faces)



def grid_uv(cell_count, swizzle=[1, 0]):
	return npx.cartesian_product([npx.subdivide(0., 1., cell_count[i]) for i in range(2)], swizzle=swizzle)

def polygon_uv(vertices):
	bbox = npx.aabb(vertices)
	return np.array([bbox.normalize_point(x) for x in vertices])


def auto_uv(mesh, scale=1.0):	#automatic planar UV mapping based on face orientation

	uvs = []

	for i, face in enumerate(mesh.faces):

		normal = face.unit_normal	#mesh.face_normal(i)
		axis = np.argmax(np.abs(normal))

		if axis == 0:
			uv = face[:, [1, 2]]	# * np.array([1, np.sign(normal[0])])
		elif axis == 1:
			uv = face[:, [0, 2]]	# * np.array([1, np.sign(normal[1])])
		else:
			uv = face[:, [0, 1]]	# * np.array([1, np.sign(normal[2])])

		uvs.extend(uv * scale)

	mesh.uvs = uvs





def solidify(mesh, thickness=0.2, offset=0.0, epsilon=1e-8):

	if thickness <= 0:
		raise ValueError("Thickness must be positive")

	if not -1 <= offset <= 1:
		raise ValueError("Offset must be between -1 and 1")

	vertices = np.asarray(mesh.vertices, dtype=float)
	faces = [list(face) for face in mesh.indices]

	# Weld coincident vertices
	lookup = {}
	welded = []
	mapping = []

	for p in vertices:
		key = tuple(np.round(p / epsilon).astype(np.int64))

		if key not in lookup:
			lookup[key] = len(welded)
			welded.append(p)

		mapping.append(lookup[key])

	vertices = np.asarray(welded, dtype=float)
	faces = [[mapping[i] for i in face] for face in faces]

	# Validate faces
	seen = set()

	for face in faces:

		if len(set(face)) < 3:
			raise ValueError("Degenerate face detected")

		key = tuple(sorted(face))

		if key in seen:
			raise ValueError("Duplicate face detected")

		seen.add(key)

	"""# Calculate face normals and vertex normals
	normals = np.zeros_like(vertices)
	edges = defaultdict(list)

	for fi, face in enumerate(faces):

		p = vertices[face]
		n = np.zeros(3)

		# Newell's method
		for a, b in zip(p, np.roll(p, -1, axis=0)):
			n += [
				(a[1] - b[1]) * (a[2] + b[2]),
				(a[2] - b[2]) * (a[0] + b[0]),
				(a[0] - b[0]) * (a[1] + b[1])
			]

		if np.linalg.norm(n) < epsilon:
			raise ValueError("Degenerate face detected")

		for i in face:
			normals[i] += n

		for a, b in zip(face, face[1:] + face[:1]):
			edges[tuple(sorted((a, b)))].append((a, b, fi))"""

	# Calculate face normals and vertex normals
	normals = np.zeros_like(vertices)
	edges = defaultdict(list)
	
	for fi, (face, n) in enumerate(zip(faces, mesh.face_normals)):
	
		if np.linalg.norm(n) < epsilon:
			raise ValueError("Degenerate face detected")
	
		normals[face] += n
	
		for a, b in zip(face, face[1:] + face[:1]):
			edges[tuple(sorted((a, b)))].append((a, b, fi))

	

	# Validate topology
	for edge, uses in edges.items():

		if len(uses) > 2:
			raise ValueError(
				f"Non-manifold edge: {vertices[list(edge)]}, "
				f"used by {len(uses)} faces"
			)

		if len(uses) == 2:

			a, b = uses[0][:2]
			c, d = uses[1][:2]

			if a == c and b == d:
				print("Same winding:", vertices[[a, b]])	#raise ValueError("Inconsistent face winding")


	# Normalize vertex normals
	lengths = np.linalg.norm(normals, axis=1)

	if np.any(lengths < epsilon):
		raise ValueError("Cannot calculate vertex normals")

	normals /= lengths[:, None]

	# Offset surfaces
	front = vertices + normals * thickness * (1 + offset) / 2
	back = vertices - normals * thickness * (1 - offset) / 2

	result = type(mesh)()

	# Front and back
	for face in faces:
		result.add_face(front[face].tolist())
		result.add_face(back[face[::-1]].tolist())

	# Boundary walls
	for uses in edges.values():

		if len(uses) != 1:
			continue

		a, b, _ = uses[0]

		result.add_face([
			front[a].tolist(),
			back[a].tolist(),
			back[b].tolist(),
			front[b].tolist()
		])

	return result
