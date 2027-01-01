from numbers import Integral, Number
import numpy as np
import pyx.numpyx as npx
import pyx.mat.mat as mat
#from pyx.array_utility import find_indices
import pyx.collectionsx as cl
from pyx.collectionsx import flatten, List, lshift, graph
import math
import pyx.osx as osx
import itertools
from itertools import product
from multipledispatch import dispatch
import copy
from pyx.mat.transform import Node2D, Node3D, quaternion, Transform, R2
from pyx.generic.generic import Element
from functools import reduce, partial

EPSILON = 1e-9
TAU = math.pi * 2.

def safe_divide(a, b):
	a = np.asarray(a, dtype=float)
	b = np.asarray(b, dtype=float)

	result = np.ones(np.broadcast_shapes(a.shape, b.shape), dtype=float)
	np.divide(a, b, out=result, where=b != 0)

	return result
	
	#b = np.where(b == 0, 1, b)
	#return a / b

def aabb_xform(source, target):
	"""
	Returns a transformation that maps a source AABB (rect) onto a target AABB.

	The transformation consists of scaling and translation:
	- Scaling adjusts the source dimensions to match the target dimensions.
	- Translation aligns the scaled source position with the target position.

	Args:
		source (rect): The original AABB.
		target (rect): The destination AABB.

	Returns:
		Transform: A transformation that maps the source AABB onto the target AABB.
	"""

	# Calculate the scale needed to match the source size to the target size.
	scale = safe_divide(target.size, source.size)

	# Calculate the translation needed to match the source min to the target min.
	translation = target.min - source.min * scale	#offset

	return Transform.axis_aligned(translation, scale)

class shape(Element):
	@property
	def dim(self): raise NotImplementedError
	
	def _transform_copy(self, method, *args):
		result = copy.deepcopy(self)
		getattr(result, method)(*args)
		return result

	def scale(self, value): raise NotImplementedError

	def translate(self, value): raise NotImplementedError

	def scale_at(self, value, pivot=None):
		if pivot is None:
			pivot = np.zeros(self.dim)

		result = copy.deepcopy(self)
		return (result - pivot) * value + pivot

	def __add__(self, value): return self._transform_copy('translate', value)

	def __sub__(self, value): return self.__add__(-value)

	def __mul__(self, value): return self._transform_copy('scale', value)

	def __truediv__(self, value): return self.__mul__(1. / value)

	def __matmul__(self, value): return self.apply_matrix(value)
	
	__rmul__ = __mul__
	
	__rmatmul__ = __matmul__

	def apply_matrix(self, matrix): raise NotImplementedError

	def copy(self): return copy.copy(self)

	def deepcopy(self): return copy.deepcopy(self)

	def __contains__(self, point):
		return self.contains(point)

	def contains(self, point):
		raise NotImplementedError

	@property
	def aabb(self): raise NotImplementedError

	@aabb.setter
	def aabb(self, value):
		current = self.aabb
	
		scale = safe_divide(value.size, current.size)
		offset = value.min - current.min * scale
	
		result = (self * scale) + offset
	
		if isinstance(self, list):
			self[:] = result
		else:
			self.__dict__.update(copy.deepcopy(result.__dict__))
	
	@property
	def xform(self):
		transform = getattr(self, 'attrib', {}).get('transform')
	
		if transform is None:
			transform = Transform.identity(self.dim)
			
			"""pivot = np.ones(self.dim) * .5
			transform.position = self.aabb.denormalize_point(pivot)
			self.aabb = self.aabb.set_position(pivot, np.zeros(self.dim))"""	#group.aabb represents the combined bounds of its children. You shouldn't assign a modified AABB to a group as if it were a single primitive.
			
			self.xform = transform
	
		return transform
	#def xform(self): return getattr(self, 'attrib', {}).get('transform', Transform.identity(self.dim))	#, None)

	@xform.setter
	def xform(self, value): self.set(transform=value)
	
	@property
	def local_aabb(self): return self.apply_matrix(self.xform.matrix).aabb	#return (self @ self.xform.matrix).aabb

	@property
	def global_aabb(self): return self.apply_matrix(self.xform.global_matrix).aabb	#return (self @ self.xform.global_matrix).aabb

	@global_aabb.setter
	def global_aabb(self, value):
		self.xform.global_matrix = self._get_aabb_transform(value, self.xform.global_matrix)
	
	@local_aabb.setter
	def local_aabb(self, value):
		self.xform.matrix = self._get_aabb_transform(value, self.xform.matrix)

	def _get_aabb_transform(self, value, matrix=None):
		current = self.aabb if matrix is None else self.apply_matrix(matrix).aabb
	
		scale = safe_divide(value.size, current.size)
		offset = value.min - current.min * scale
	
		adjustment = Transform.axis_aligned(offset, scale)
	
		if matrix is not None:
			adjustment.matrix = adjustment.matrix @ matrix
	
		return adjustment.matrix



class curve:
	# Parametric curve

	def get_point01(self, t):
		raise NotImplementedError

	def sample(self, steps=100):
		return polyline(
			[self.get_point01(t) for t in np.linspace(0., 1., steps)],	#steps + 1)],
			closed=False
		)

	def approx_length(self, resolution=100):
		return self.sample(resolution).perimeter

	def sample_by_size(self, size, resolution=100):
		if size <= 0:
			raise ValueError("size must be positive")

		length = self.approx_length(resolution)
		steps = max(2, math.ceil(length / size))

		return self.sample(steps)

	def get_points01(self, ts):
		return points([self.get_point01(t) for t in ts])
	
	def random_points(self, n, closed=False):
		return self.get_points01(sorted(np.random.random(n)))

	def set_position(self, t, value):
		return self + (np.asarray(value) - self.get_point01(t))

	def subcurve(self, start=0.0, end=1.0):
		start = float(start)
		end = float(end)
	
		if not 0 <= start <= 1:
			raise ValueError('start must be in [0, 1]')
	
		if not 0 <= end <= 1:
			raise ValueError('end must be in [0, 1]')
	
		if start > end:
			raise ValueError(f'start ({start}) must be <= end ({end})')
	
		return self._subcurve(start, end)
	
	def _subcurve(self, start, end):
		raise NotImplementedError



def connect_curves(curves):	# Translate each curve so its starting point matches the previous curve's endpoint, forming a continuous path.

	current = curves[0].get_point01(1)

	for i in range(1, len(curves)):
		curves[i] = curves[i].set_position(0, current)
		current = curves[i].get_point01(1)

	return curves



class rect_like(shape):	#interval
	def __init__(self, min, size):
		self.min = np.asarray(min)
		self.size = np.asarray(size)

	@property
	def center(self): return self.min + self.extents
	@center.setter
	def center(self, value): self.min = value - self.extents
	
	@property
	def extents(self): return self.size * 0.5
	@extents.setter
	def extents(self, value): self.size = value * 2.
	
	@property
	def max(self): return self.min + self.size
	@max.setter
	def max(self, value): self.min = value - self.size

	@classmethod
	def min_size(cls, min, size):
		obj = cls.__new__(cls)     # cria objeto da classe correta
		rect_like.__init__(obj, min, size)  # inicializa como rect_like
		return obj

	@classmethod
	def min_max(cls, min, max): return cls.min_size(min, np.asarray(max) - np.asarray(min))

	@classmethod
	def center_size(cls, center, size): return cls.min_size(np.asarray(center) - np.asarray(size) * 0.5, np.asarray(size))

	@property
	def aabb(self): return rect(self.min, self.size)
	@aabb.setter
	def aabb(self, value):
		self.min = value.min
		self.size = value.size

	def translate(self, value):
		self.min += value

	def scale(self, value):
		self.size *= value
	#def __add__(self, vector): return type(self).min_size(self.min + vector, self.size)

	#def __mul__(self, value): return type(self).min_size(self.min, self.size * value)
	
	@property
	def dim(self): return len(self.min)

	def __repr__(self): return f'{type(self).__name__}(min={self.min}, size={self.size})'

	def __str__(self): return self.__repr__()

	def astype(self, dtype): return type(self).min_size(self.min.astype(dtype), self.size.astype(dtype))

	def asint(self): return self.astype(int)


class rect(rect_like):
	
	def normalize_point(self, value): return safe_divide(value - self.min, self.size)
	def normalize_point_component(self, value, axis=0): return (value - self.min[axis]) / self.size[axis]

	def denormalize_point(self, value): return value * self.size + self.min
	def denormalize_point_component(self, value, axis=0): return value * self.size[axis] + self.min[axis]

	def denormalize_points(self, value): return [self.denormalize_point(x) for x in value]
	
	def normalize_vector(self, value): return safe_divide(value, self.size)

	def denormalize_vector(self, value): return value * self.size

	def normalize_rect(self, value):
		return rect(self.normalize_point(value.min), self.normalize_vector(value.size))

	def denormalize_rect(self, value):
		return rect(self.denormalize_point(value.min), self.denormalize_vector(value.size))

	def set_axis_position(self, pivot, value, axis=0): #pivot is normalized and value is not normalized
		result = rect(self.min, self.size)
		result.min[axis] += (value - result.denormalize_point_component(pivot, axis=axis))
		return result
		
	def set_position(self, pivot, value): #pivot is normalized and value is not normalized
		return rect(self.min + (value - self.denormalize_point(pivot)), self.size)

	def clamp(self, point): return clamp(point, self.min, self.max)

	def clamp_rect(self, value): return rect.min_max(self.clamp(value.min), self.clamp(value.max))
	
	def contains_point(self, point):
		return npx.contains(self.min, self.max, point)
		#return all(self.min[i] <= x and x <= self.max[i] for i, x in enumerate(point))

	def contains_rect(self, rect):
		return self.contains_point(rect.min) and self.contains_point(rect.max)

	def distances(a, b):
		return [max(a.min[i] - b.max[i], b.min[i] - a.max[i], 0) for i in range(len(a.min))]

	def chebyshev_distance(a, b): return max(rect.distances(a, b))
	
	def euclidean_distance(a, b): return sqrt(sum(x ** 2 for x in rect.distances(a, b)))

	def manhattan_distance(a, b): return sum(rect.distances(a, b))

	def padding(self, left, right, relative=False):
		if relative:
			left = self.denormalize_vector(left)
			right = self.denormalize_vector(right)
		return rect.min_max(self.min + left, self.max - right)

	def expand(self, amount):
		padding = -np.full(len(self.min), amount)
		return self.padding(padding, padding)

	def bounds(self, obj_size, obj_pivot=None):
		if obj_pivot is None:
			obj_pivot = np.full(len(obj_size), 0.5)
		return self.padding(obj_size * obj_pivot, obj_size * (1 - obj_pivot))

	def random_point(self): return np.random.uniform(self.min, self.max)	#npx.random_range(self.min, self.max)
		
	def axis_intersection(a, b, axis=0):
		start = max(a.min[axis], b.min[axis])
		stop = min(a.max[axis], b.max[axis])
		return None if stop < start else (start, stop)

	def intersection(a, b):
		start = []
		stop = []
		for i in range(len(a.min)):
			interval = rect.axis_intersection(a, b, i)
			if interval is None:
				return None
			start.append(interval[0])
			stop.append(interval[1])
		return rect.min_max(np.array(start), np.array(stop))

	def volume(self): return np.prod(self.size)

	def contains_rect_percent(self, other, percent=1.0):
		inter = rect.intersection(self, other)
		return False if inter is None else inter.volume() / other.volume() >= percent

	def subrects(self, ls, normalized=False):
		return [self.normalize_rect(x) if normalized else x for x in ls if self.contains_rect(x)]

	def slice_by_cell_count(self, cell_count): return self.slice_by_cell_size(self.size / np.array(cell_count, dtype=float))

	def slice_by_cell_size(self, cell_size):
		cell_count = np.ceil(self.size / cell_size).astype(int)
		return [ rect.min_max(x.min, np.minimum(x.max, self.max)) for x in grid(cell_size, offset=self.min).cells(cell_count)]
		return result

	def axis_scale(self, value, pivot=0.5, axis=0):
		delta = value - self.size[axis]
		self.min[axis] -= delta * pivot
		self.size[axis] = value
	
	def face_center(rect, axis, dir):  # dir -> -1: left/down/back and so on..., 1: right/up/front and so on...
		return rect.center + rect.extents[axis] * ei(axis, len(rect.center)) * dir
	
	def face(rect, axis, dir):  # dir -> -1: left/down/back, 1: right/up/front
		size = np.concatenate((rect.size[:axis], [0.0], rect.size[axis+1:]), axis=0)
		return rect.center_size(rect.face_center(axis, dir), size)

	def ndface_centers(self, axes):	#The faces are parallel to the Euclidean space defined by the axes
		p = [[0.5] if i in axes else [0.0, 1.0] for i in range(self.dim)]
		#print(p)
		return [self.denormalize_point(np.array(x)) for x in product(*p)]

	def ndfaces(self, axes):
		centers = self.ndface_centers(axes)
		return [rect.center_size(center, np.array([self.size[i] if i in axes else 0.0 for i in range(self.dim)])) for center in centers]

	@property
	def vertices(self): return points(list(product(*zip(self.min, self.max)))).set(**getattr(self, 'attrib', {}))

	@property
	def corners(self):
		# Generate corners in Gray-code order:
		# consecutive corners differ in exactly one coordinate.
		n = self.dim
	
		points = [
			[
				self.min[j] if not ((i ^ (i >> 1)) >> j & 1)
				else self.max[j]
				for j in range(n)
			]
			for i in range(1 << n)
		]
	
		return polyline(points, closed=True)

	"""def __matmul__(self, M):
		M = np.asarray(M, dtype=float)
		return self.corners @ M
		#return self.corners.transform(M)"""

	def apply_matrix(self, matrix): return self.corners.apply_matrix(matrix)

class rect2(rect):
	def __init__(self, x, y, width, height):
		super().__init__(np.array([x, y]), np.array([width, height]))

	def bottom_left(rect): return rect.denormalize_point(np.array([0, 0]))
	def bottom_right(rect): return rect.denormalize_point(np.array([1, 0]))
	def top_left(rect): return rect.denormalize_point(np.array([0, 1]))
	def top_right(rect): return rect.denormalize_point(np.array([1, 1]))
	
	def side(rect, axis, dir):  # dir -> 0: left/down, 1: right/up
		return line([
			rect.denormalize_point(np.array([dir, i])[[axis, 1 - axis]])
			for i in [0.0, 1.0]
		])
	def left(rect): return rect2.side(rect, axis=0, dir=0)
	def right(rect): return rect2.side(rect, axis=0, dir=1)
	def bottom(rect): return rect2.side(rect, axis=1, dir=0)
	def top(rect): return rect2.side(rect, axis=1, dir=1)

	def area(rect): return rect.size[0] * rect.size[1]

	def line_at(rect, t, axis=0):	#result is a line parallel to axis
		u = npx.ei(1 - axis, 2) * t
		v = npx.ei(axis, 2)
		return line([rect.denormalize_point(u + v * i) for i in range(2)])

	def lines(rect, n, axis=0):
		return [rect2.line_at(rect, t, axis=axis) for t in subdivide(0.0, 1.0, n)]

def rect3(x, y, z, width, height, depth): return rect(np.array([x, y, z]), np.array([width, height, depth]))

def hypercube(length, dim):  # Creates a dim-dimensional cube with equal side lengths
	return rect(np.zeros(dim), np.ones(dim) * length)

def square(length):  # 2D hypercube
	return hypercube(length, 2)

def cube(length):  # 3D hypercube
	return hypercube(length, 3)



class grid:
	def __init__(self, cell_size, offset=None, cell_gap=None):
		self.cell_size = np.array(cell_size)
		self.offset = np.zeros(len(cell_size)) if offset is None else np.array(offset)
		self.cell_gap = np.zeros(len(cell_size)) if cell_gap is None else np.array(cell_gap)

	def cell_min(self, index):
		return self.offset + (self.cell_size + self.cell_gap) * index

	def cell_index(self, point):
		return (point - self.offset) // (self.cell_size + self.cell_gap)

	def snap_point(self, point, to=np.zeros(2)):
		index = self.cell_index(point).astype(int)
		return self.cell(index).denormalize_point(to)

	def snap_points(self, points, to=np.zeros(2)): return [self.snap_point(x, to) for x in points]

	def snap_rect(self, rct): return rect.min_max(self.snap_point(rct.min, np.zeros(2)), self.snap_point(rct.max, np.ones(2)))
		
	def cell(self, index):
		return rect(self.cell_min(index), self.cell_size)

	def lines(self, min_index, max_index, axis=None):
		result = []
		if axis is None:
			for i in range(len(min_index)):
				result += self.lines(min_index, max_index, i)
		else:
			for i in range(min_index[axis], max_index[axis]):
				a = np.array(min_index)
				b = np.array(max_index)
				a[axis] = b[axis] = i
				result.append(line([self.cell_min(a), self.cell_min(b)]))
		return result

	def cells(self, stop, start=None, swizzle=None):
		start = np.zeros(len(stop)) if start is None else start
		swizzle = list(range(len(stop))) if swizzle is None else swizzle
		start = np.array(start)[swizzle]
		stop = np.array(stop)[swizzle]
		ranges = [list(range(int(start[i]), int(stop[i]))) for i in range(len(start))]
		indices = itertools.product(*ranges)
		indices = [np.array(x)[swizzle] for x in indices]
		return [self.cell(np.array(x)) for x in indices]


#POINT-POINT AABB
@dispatch(np.ndarray, np.ndarray)
def aabb(a, b): return rect.min_max(np.minimum(a, b), np.maximum(a, b))

#RECT-POINT AABB
@dispatch(rect, np.ndarray)
def aabb(a, b): return rect.min_max(np.minimum(a.min, b), np.maximum(a.max, b))

#RECT-RECT AABB
@dispatch(rect, rect)
def aabb(a, b): return rect.min_max(np.minimum(a.min, b.min), np.maximum(a.max, b.max))

#@dispatch(list)
#def aabb(*points):
#	return rect.min_max(np.minimum.reduce(points), np.maximum.reduce(points))

@dispatch(list)
def aabb(args): #args can contain np.ndarray and rect
	if len(args) == 1:
		if isinstance(args[0], rect):
			return args[0]
		else:	#1d numpy
			return rect(args[0], np.zeros(len(args[0])))
	result = aabb(args[0], args[1])
	for i in range(2, len(args)):
		result = aabb(result, args[i])

	return result


@dispatch(np.ndarray)
def aabb(arr): #args can contain np.ndarray and rect
	if arr.ndim != 2:
		raise TypeError("Expected 2D array")
	return aabb(list(arr))

def set_aabb(p, value):	#p is a list of points
	current = aabb(p)
	return [value.denormalize_point(current.normalize_point(x)) for x in p]


#point([x, y]) → one coordinate.
#points([[x1, y1], [x2, y2]]) → collection of coordinates.

class point(np.ndarray, shape):

	def __new__(cls, input_array, **attrs):
		input_array = np.array(input_array, copy=True)
		obj = np.ndarray.__new__(cls, input_array.shape, dtype=input_array.dtype)
		obj[...] = input_array

		return Element.init(obj, **attrs)

	def __array_finalize__(self, obj):
		if obj is None:
			return

		for k, v in getattr(obj, "__dict__", {}).items():
			setattr(self, k, copy.deepcopy(v))	#v)

	@property
	def dim(self): return self.shape[0]

	@property
	def aabb(self):
		return aabb([self])

	@aabb.setter
	def aabb(self, value):
		self[:] = set_aabb([self], value)[0]

	def apply_matrix(self, matrix):
		res = self.deepcopy()
		res[:] = npx.affine_transform(matrix, self)[0]
		return res

	def __repr__(self):
		name = type(self).__name__
		return f"{name}({np.asarray(self)}, attrs={self.__dict__})"

	@property
	def vertex_centroid(self):
		return self.copy()

	@vertex_centroid.setter
	def vertex_centroid(self, value):
		self[:] = value

	def swizzle(self, axes):
		self[:] = self[axes]
		return self

class points(np.ndarray, shape):

	def __new__(cls, input_array, **attrs):
		input_array = np.array(input_array, copy=True)
		obj = np.ndarray.__new__(cls, input_array.shape, dtype=input_array.dtype)
		obj[...] = input_array
	
		return Element.init(obj, **attrs)
	"""def __new__(cls, input_array, **attrs):
		input_array = np.array(input_array, copy=True)
		obj = np.ndarray.__new__(cls, input_array.shape, dtype=input_array.dtype)
		obj[...] = input_array

		for k, v in attrs.items():
			setattr(obj, k, v)

		return obj"""

	def __array_finalize__(self, obj):

		if obj is None:
			return

		# copy attributes automatically
		for k, v in getattr(obj, "__dict__", {}).items():
			setattr(self, k, v)

	def __getitem__(self, key):
		result = super().__getitem__(key)
	
		if isinstance(result, np.ndarray) and result.ndim == 1:
			return result.view(point)
	
		return result
	
	@property
	def dim(self): return self.shape[1]
	
	@property
	def aabb(self):
		return aabb(self)

	@aabb.setter
	def aabb(self, value):
		self[:] = set_aabb(self, value)

	def apply_matrix(self, matrix):
		res = self.deepcopy()
		res[:] = npx.affine_transform(matrix, self)
		return res

	def __repr__(self):
		name = type(self).__name__
		return f"{name}({np.asarray(self)}, attrs={self.__dict__})"

	@property
	def vertex_centroid(p):
		return np.mean(p, axis=0)
	
	@vertex_centroid.setter
	def vertex_centroid(p, value):
		p[:] += value - p.vertex_centroid

	def append(self, point):
		new_array = np.append(self, point, axis=0)
		return new_array.view(type(self))

	def insert(self, index, point):
		new_array = np.insert(self, index, point, axis=0)
		return new_array.view(type(self))

	def extend(self, points):
		new_array = np.append(self, points, axis=0)
		return new_array.view(type(self))
	
	def swizzle(self, axes):
		self[:] = [x[axes] for x in self]
		return self

	def translate(self, value):
		self[:] += value

	def scale(self, value):
		self[:] *= value

	def __add__(self, value): return super().__add__(value)
	def __mul__(self, value): return super().__mul__(value)
	def __sub__(self, value): return super().__sub__(value)
	def __truediv__(self, value): return super().__truediv__(value)

def elbow_connector1(start, end, x=0): return polyline([start, np.array([start[x], end[1 - x]]), end])

def elbow_connector2(start, end, x=0, t=0.5):
	y = npx.lerp(start[1 - x], end[1 - x], t)
	return polyline([start, np.array([start[x], y]), np.array([end[x], y]), end])

#In geometry, a set of points are said to be concyclic (or cocyclic) if they lie on a common circle. A polygon whose vertices are concyclic is called a cyclic polygon, and the circle is called its circumscribing circle or circumcircle.
def cyclic_polygon(angles, r=1, center=np.zeros(2)):
	return [npx.polar_to_cartesian(r, x) + center for x in angles]

def radar_polygon(radii, center=np.zeros(2)):
	angles = np.arange(0.0, math.pi * 2.0, math.pi * 2.0 / len(radii))
	return [npx.polar_to_cartesian(r, theta) + center for r, theta in zip(radii, angles)]


class ball(shape):
	def __init__(self, center, radius):
		self.center = np.asarray(center, dtype=float)
		self.radius = radius

	@property
	def dim(self): return self.center.size

	@property
	def diameter(self): return self.radius * 2

	@property
	def surface_area(self):
		n = self.dim
		return 2 * np.pi ** (n / 2) * self.radius ** (n - 1) / math.gamma(n / 2)

	@property
	def volume(self):
		n = self.dim
		return np.pi ** (n / 2) * self.radius ** n / math.gamma(n / 2 + 1)

	@property
	def aabb(self):
		return rect.center_size(self.center, np.ones(self.dim) * self.diameter)

	@aabb.setter
	def aabb(self, value):
		self.center = value.center
		self.radius = min(*value.extents)

	def translate(self, value):
		self.center += value

	def scale(self, value):
		value = np.asarray(value, dtype=float)
	
		if value.ndim > 0 and not np.allclose(value, value[0]):
			self.__class__ = ellipsoid
			self.size = np.full(self.dim, self.diameter) * value
		else:
			self.radius *= value[0] if value.ndim else value
	
		return self

	def contains_point(self, point, epsilon=1e-12):
		return np.linalg.norm(np.asarray(point) - self.center) <= self.radius + epsilon

	def random_point(self):  # Uniform random point inside the n-sphere
		r = self.radius * np.random.random() ** (1 / self.dim)
		return ball(self.center, r).random_point_on_surface()

	def random_point_on_surface(self):  # Uniform random point on the n-sphere surface
		direction = np.random.normal(size=self.dim)
		direction /= np.linalg.norm(direction)

		return self.center + direction * self.radius

	def point_at(self, coords):
		# Normalized coordinates: [radius, angle_0, ..., angle_n]
	
		coords = np.asarray(coords, dtype=float)
	
		r = self.radius * coords[0]
	
		if self.dim == 1:
			return self.center + np.array([r if coords[1] >= 0.5 else -r])
	
		angles = coords[1:] * np.pi
		angles[-1] *= 2.0
	
		return self.center + npx.hyperspherical_to_cartesian(r, angles)

	def normal_at(self, point):  # Returns the outward normal (not normalized)
		return np.asarray(point) - self.center

	def unit_normal_at(self, point):  # Returns the normalized outward normal
		return npx.normalize(self.normal_at(point))

	def surface_points(self, subdivisions=16):
		# One subdivision count for each hyperspherical angle
		subdivisions = np.broadcast_to(subdivisions, self.dim - 1)
	
		# Generate angular coordinates:
		# - First angles span [0, 1], including both endpoints (0 to pi).
		# - The last angle spans [0, 1), excluding the endpoint (0 to 2*pi),
		#   because 0 and 2*pi represent the same direction.
		ranges = [
			np.linspace(0.0, 1.0, n + 1)
			for n in subdivisions[:-1]
		]
	
		ranges.append(
			np.linspace(0.0, 1.0, subdivisions[-1], endpoint=False)
		)
	
		# Generate the Cartesian product of all angular combinations
		# and evaluate each point on the sphere's surface (normalized radius = 1).
		return [
			self.point_at([1.0, *angles])
			for angles in itertools.product(*ranges)
		]



class circle(ball, curve):	#disk

	def angle_of(self, point):
		delta = point - self.center
		return np.arctan2(delta[1], delta[0])

	def get_point(self, theta): return npx.polar_to_cartesian(self.radius, theta) + self.center		

	def get_point01(self, t): return self.get_point(t * 2 * np.pi)

	@property
	def perimeter(self): return self.surface_area	#self.diameter * math.pi

	@property
	def area(self): return self.volume	#math.pi * self.radius ** 2

	def tangent(self, theta):
		p = self.get_point(theta)
		r = p - self.center
		t = np.array([-r[1], r[0]])  # 90° rotation
		return line([p, p + t])

	def apply_matrix(self, matrix):
		return ellipse(self.center, self.radius * np.ones(2)).apply_matrix(matrix)


class ellipse(rect_like, curve):

	def __init__(self, center, size):
		super().__init__(center - size * 0.5, size)

	@property
	def a(self): return max(self.extents)	# semi-major

	@property
	def b(self): return min(self.extents)	# semi-minor

	@property
	def major_axis(self):
		d = npx.ei(self.orientation, 2) * self.a
		return line(self.center + np.array([-d, d]))

	@property
	def minor_axis(self):
		d = npx.ei(1 - self.orientation, 2) * self.b
		return line(self.center + np.array([-d, d]))

	@property
	def orientation(self): return 0 if self.size[0] >= self.size[1] else 1

	@property
	def c(self): return np.sqrt(self.a**2 - self.b**2)	# Focal distance

	@property
	def foci(self):
		"""
		Returns both foci as np arrays
		"""
		d = npx.ei(self.orientation, 2) * self.c
		#print(d)
		return self.center + np.array([-d, d])

	@property
	def eccentricity(self): return self.c / self.a

	@property
	def area(self): return np.pi * self.a * self.b

	@property
	def perimeter(self):
		# Ramanujan approximation
		h = ((self.a - self.b)*2) / ((self.a + self.b)*2)
		return np.pi * (self.a + self.b) * (1 + (3*h)/(10 + np.sqrt(4 - 3*h)))

	def directrices(self):
		"""
		Returns the two directrix lines as (point, direction)
		"""
		e = self.eccentricity
		d = self.a / e
		ei = npx.ei(self.orientation, 2)
		return [line([self.center + ei * d * sgn, ei]) for sgn in [-1, 1]]

	# =========================
	# Parametric point
	# =========================
	def get_point(self, t):	#Standard parametric equation (centered)
		return np.array([np.cos(t), np.sin(t)]) * self.extents + self.center

	def get_point01(self, t):
		return self.get_point(2 * np.pi * t)
	
	# =========================
	# Radius from focus (Kepler form)
	# =========================
	def radius_from_focus(self, theta):	#ellipse_radius
		"""
		Polar form relative to focus (important for orbits)
		"""
		e = self.eccentricity
		return self.a * (1 - e**2) / (1 + e * np.cos(theta))


	def point_from_focus_angle(self, theta, focus_index=0):
		"""
		Return point on ellipse given the angle from a focus (true anomaly)
		"""
	
		r = self.radius_from_focus(theta)
	
		focus = self.foci[focus_index]
	
		v = np.array([np.cos(theta), np.sin(theta)])
	
		# flip direction if using second focus
		if focus_index == 0:
			v = -v
	
		if self.orientation == 1:
			v = v[::-1]
	
		return focus + r * v

	
	@classmethod
	def from_a_e(cls, a, e, center=(0, 0), orientation=0):
		"""
		Create an ellipse from:
			a: semi-major axis
			e: eccentricity (0 <= e < 1)
			center: (cx, cy)
		horizontal: major axis orientation
		"""
		if not (0 <= e < 1):
			raise ValueError("Eccentricity must be in [0, 1)")

		b = a * np.sqrt(1 - e**2)
		size = np.array([2*a, 2*b])
		return cls(center, size[[orientation, 1 - orientation]])

	# =========================
	# True anomaly from point
	# =========================
	def true_anomaly(self, p, focus_index=0):
		"""
		Angle of a point on the ellipse measured from a focus
		"""
		f = self.foci[focus_index]
		v = np.array(p) - f
		return np.arctan2(v[1], v[0])
	
	
	# =========================
	# True anomaly -> eccentric anomaly
	# =========================
	def eccentric_anomaly(self, theta):
		e = self.eccentricity
		return 2 * np.arctan2(
			np.sqrt(1 - e) * np.sin(theta/2),
			np.sqrt(1 + e) * np.cos(theta/2)
		)
	
	# =========================
	# Eccentric anomaly -> true anomaly
	# =========================
	def true_from_eccentric(self, E):
		e = self.eccentricity
		return 2 * np.arctan(np.sqrt((1 + e)/(1 - e)) * np.tan(E/2))
	
	
	# =========================
	# Sector area from focus
	# =========================
	def sector_area_from_focus(self, theta1, theta2):
		a = self.a
		b = self.b
		e = self.eccentricity
	
		E1 = self.eccentric_anomaly(theta1)
		E2 = self.eccentric_anomaly(theta2)
	
		return (a*b/2) * ((E2 - e*np.sin(E2)) - (E1 - e*np.sin(E1)))
	
	
	# =========================
	# Area swept from focus starting at theta0
	# =========================
	def angles_from_area(self, area, theta0=0):
		"""
		Return (theta_start, theta_end) that sweep a given area
		from a focus.
		"""
	
		a = self.a
		b = self.b
		e = self.eccentricity
	
		E0 = self.eccentric_anomaly(theta0)
	
		target = area
	
		# initial guess
		E = E0 + target/(a*b/2)
	
		for _ in range(10):
			f = (a*b/2)*((E - e*np.sin(E)) - (E0 - e*np.sin(E0))) - target
			df = (a*b/2)*(1 - e*np.cos(E))
			E -= f/df
	
		theta_end = self.true_from_eccentric(E)
	
		# normalize to [0, 2π)
		theta_end = theta_end % (2*np.pi)
	
		return theta0 % (2*np.pi), theta_end


	def apply_matrix(self, matrix):
		xform = Node2D()
		xform.matrix = matrix
	
		result = copy.deepcopy(self)
	
		result.center = result.center.astype(float) + xform.position
		result.size = result.size.astype(float) * xform.scale
		result.xform = Node2D(rotation = xform.rotation)
	
		return result


class arc(curve):	#circle, curve):
	def __init__(self, center, radius, start, end): #start is start angle and end is end angle
		super().__init__(center, radius)
		self.start = start
		self.end = end

	@property	#angular difference
	def delta(self): return self.end - self.start
	
	@property	#nonnegative angular sweep, counterclockwise, in [0,2π)
	def sweep(self): return self.delta % math.tau
	
	@property	#shortest signed angular difference in [−π,π)
	def signed_sweep(self): return (self.delta + math.pi) % math.tau - math.pi

	
	def get_point01(self, t):
		t = npx.clamp01(t)
		return self.get_point(self.start + self.sweep * t)

	def contains_angle(self, a):
		s = self.start
		t = self.signed_sweep
	
		if t >= 0:
			return 0 <= (a - s) % (2*math.pi) <= t
		else:
			return 0 >= (a - s) % (2*math.pi) >= t

	@property
	def aabb(self):
		c = self.center
		r = self.radius
	
		angles = [self.start, self.end]
	
		for i in range(4):
			a = math.pi/2. * i
			if self.contains_angle(a):
				angles.append(a)
	
		points = [self.get_point(a) for a in angles]
		
		return aabb(points)

	@aabb.setter
	def aabb(self, value):
		cur = self.aabb
	
		scale = safe_divide(value.size, cur.size)	#value.size / cur.size
	
		# arcs must remain circular → use uniform scale
		s = min(scale)
	
		self.center = (self.center - cur.min) * s + value.min
		self.radius *= s

	def split(self, divisions):
		if isinstance(divisions, Integral):
			if divisions < 1:
				raise ValueError("divisions must be at least 1")

			weights = np.ones(divisions, dtype=float)
		else:
			weights = np.asarray(divisions, dtype=float)

			if weights.ndim != 1 or len(weights) == 0:
				raise ValueError("weights must be a non-empty 1D sequence")

			if not np.all(np.isfinite(weights)) or np.any(weights <= 0):
				raise ValueError("weights must be positive and finite")

		cumulative = np.concatenate(([0], np.cumsum(weights)))
		angles = self.start + (
			(self.end - self.start)
			* cumulative / cumulative[-1]
		)

		return [
			type(self)(self.center, self.radius, a, b)
			for a, b in zip(angles, angles[1:])
		]

	def _subcurve(self, start, end):
		delta = self.end - self.start
		return type(self)(self.center, self.radius,
			self.start + delta * start,
			self.start + delta * end)

	def __matmul__(self, M):
		M = np.asarray(M, dtype=float)
	
		center = (M @ np.append(self.center, 1))[:2]
		A = M[:2, :2]
	
		# Original circular basis.
		axes = A * self.radius
	
		# Calculate the transformed axis lengths.
		size = 2 * np.linalg.norm(axes, axis=0)
	
		if np.isclose(size[0], size[1]) and np.allclose(axes.T @ axes, np.eye(2) * size[0]**2 / 4):
			return type(self)(center, size[0] / 2, self.start, self.end)
	
		result = type(self)(center, size / 2, self.start, self.end)
		result.axes = axes
	
		return result


class circular_arc(arc, circle):
	pass

"""class elliptical_arc(arc, ellipse):
	def __init__(self, center, radius, start, end):
		ellipse.__init__(self, center, radius * 2)
		self.start = start
		self.end = end

	@property
	def radius(self): return self.extents"""
	
class elliptical_arc(arc, ellipse):

	def __init__(self, center, radius, start, end, rotation=0): #start is start angle and end is end angle
		ellipse.__init__(self, center, radius * 2)
		self.start = start
		self.end = end
		self.rotation = rotation

	@property
	def radius(self):
		return self.extents

	@classmethod
	def start_end(cls, start, end, radius, rotation, large_arc_flag, sweep_flag):
		start, end = np.asarray([start, end], dtype=float)
		rx, ry = np.abs(radius)

		if rx == 0 or ry == 0 or np.allclose(start, end):
			return None

		phi = math.radians(rotation)
		R = R2(phi)

		x1p, y1p = R @ ((start - end) / 2)

		scale = max(1., np.sqrt(x1p**2 / rx**2 + y1p**2 / ry**2))
		rx, ry = rx * scale, ry * scale

		rx2, ry2 = rx**2, ry**2
		denom = rx2 * y1p**2 + ry2 * x1p**2

		if np.isclose(denom, 0):
			return None

		k = np.sqrt(max(0., (rx2 * ry2 - rx2 * y1p**2 - ry2 * x1p**2) / denom))

		if large_arc_flag == sweep_flag:
			k = -k

		cxp, cyp = k * rx * y1p / ry, -k * ry * x1p / rx
		center = R.T @ [cxp, cyp] + (start + end) / 2

		u = np.array([(x1p - cxp) / rx, (y1p - cyp) / ry])
		v = np.array([(-x1p - cxp) / rx, (-y1p - cyp) / ry])

		start_angle = np.arctan2(u[1], u[0])
		delta = np.arctan2(np.cross(u, v), np.dot(u, v))

		if sweep_flag:
			delta %= math.tau
		else:
			delta = -(-delta % math.tau)

		return cls(
			center,
			np.array([rx, ry]),
			start_angle,
			start_angle + delta
		).set(transform=Node2D(rotation=phi))






class line(points, curve):	#start = self[0], end = self[1]
	
	@property
	def vector(self): return self[1] - self[0]
	
	@property
	def length(self): return np.linalg.norm(self.vector)

	@property
	def direction(self): return npx.normalize(self.vector)

	@property
	def midpoint(self): return np.mean(self, axis=0)

	#@property #in XY-plane	#return left normal
	#def normal(self): return np.array([-self.direction[1], self.direction[0]])

	@property #in XY-plane	#return right normal	# Points outward for counterclockwise (CCW) polygons and inward for clockwise (CW) polygons.
	def normal(self): return np.array([self.direction[1], -self.direction[0]])
	
	@property	#angle of inclination, from x-axis
	def angle(self): return math.atan2(self.vector[1], self.vector[0])

	@property
	def perpendicular_bisector(self): return line([self.midpoint, self.midpoint + self.normal])
	
	def padding(self, left, right, relative=False):
		if relative:
			left *= self.length
			right *= self.length
		dir = self.direction
		return line([self[0] + dir * left, self[1] - dir * right])

	def expand(self, amount, relative=False): return self.padding(-amount, -amount, relative=relative)

	def resize(self, value, pivot=0.5):
		origin = npx.lerp(*self, pivot)
		dir = self.direction
		return line([origin - dir * value * (1 - pivot), origin + dir * value * pivot])
	
	def subdivide(self, n): return polyline(npx.subdivide(self[0], self[1], n+1), closed=False).edges

	def subdivide_by_size(self, size): return polyline(npx.subdivide(self[0], self[1], size), closed=False).edges

	def coincide(a, b, tol=1e-12):
		"""Check if two N-dimensional lines coincide."""
		return all(point_on_line(a, x, tol) for x in b)

	def get_point01(self, t): return npx.lerp(*self, t)

	def _subcurve(self, start, end):
		return line([self.get_point01(start), self.get_point01(end)])


class segment(line):
	pass

class chord(line):
	def __init__(self, start, end, theta):
		super().__init__(start, end)
		self.theta = theta

	@property
	def radius(self): return self.length / (2 * np.sin(self.theta / 2))

	@property
	def distance_to_center(self): return self.radius * np.cos(self.theta / 2)

	@property
	def distance_to_circumference(self): return self.radius - self.distance_to_center

	@property
	def center(self): return self.midpoint + self.normal * self.distance_to_center

	def to_circle(self): return circle(self.center, self.radius)

	def to_arc(self, dir=-1): #dir = -1 is counterclockwise and dir = 1 is clockwise
		circle = self.to_circle()
		start_angle = circle.angle_of(self.start)
		end_angle = circle.angle_of(self.end)
		if end_angle < start_angle and dir == -1:
			end_angle += 2 * np.pi
		elif end_angle > start_angle and dir == 1:
			start_angle += 2 * np.pi
			#end_angle -= 2 * np.pi
		return circular_arc(self.center, self.radius, start_angle, end_angle)



def add_symmetrical_handles(vertices, handle_length=.1, closed=True):
	result = []
	if closed:
		for i in range(len(vertices)):
			u = vertices[i-1] - vertices[i]
			v = vertices[(i+1)%len(vertices)] - vertices[i]
			theta = npx.angle(u, v)
			alpha = (np.pi - theta) * 0.5
			result += [vertices[i] + npx.rotate(u, -alpha) * handle_length, vertices[i], vertices[i] + npx.rotate(v, alpha) * handle_length]
	else:
		result.append(vertices[0])
		for i in range(1, len(vertices) - 1):
			u = vertices[i-1] - vertices[i]
			v = vertices[(i+1)%len(vertices)] - vertices[i]
			theta = npx.angle(u, v)
			alpha = (np.pi - theta) * 0.5
			result += [vertices[i] + npx.rotate(u, -alpha) * handle_length, vertices[i], vertices[i] + npx.rotate(v, alpha) * handle_length]
		result.append(vertices[-1])
	result = lshift(result)
	return result


def truncate(vertices, t=.25):	#, closed=True):
	result = []
	for x in vertices.edges:
		result += [npx.lerp(x[0], x[1], float(t)), npx.lerp(x[0], x[1], 1-float(t))]
	if not vertices.closed:
		result[0] = vertices[0]
		result[-1] = vertices[-1]
	return polyline(result, closed=vertices.closed)

#returns the vertex indices of a polygon, a star polygon or a polygon compound, is denoted by its Schläfli symbol {p/q}, where p and q are relatively prime (they share no factors) and q ≥ 2
def polygram(p, q):	#p = total number of vertices, q = step size (how many points to skip when drawing)
	if q >= p / 2 or p < 3:
		return []
	#print(p, q)
	if math.gcd(p, q) == 1: #returns a regular polygon or a regular star polygon
		return [[(i * q) % p for i in range(p)]]
	#else math.gcd(p, q) > 1: returns a regular polygon compound
	g = math.gcd(p, q)
	return [[(j + i * q) % p for i in range(p // g)] for j in range(g)]

#a regular polygon or a regular star polygon. #A regular polygram, as a general regular polygon, is denoted by its Schläfli symbol {p/q}, where p and q are relatively prime (they share no factors) and q ≥ 2
def regular_polygram(p, q, r=1.0, center=np.zeros(2), start=0.0):	#p = total number of vertices on the circle, q = step size (how many points to skip when drawing)
	return Mesh(npx.on_circle(n=p, r=r, center=center, start=start), polygram(p, q))

def star(n, r=1.0, spoke_ratio=0.5, t=0.5, center=np.zeros(2), start=0.0):
	vertices = npx.on_circle(n=n, r=r, center=center, start=start)
	midpoints = npx.on_circle(n=n, r=r * spoke_ratio, center=center, start=start + (math.pi * 2.0 * t) / float(n))
	result = []
	for i in range(n):
		result += [vertices[i], midpoints[i]]
	return result

def gear(n, r=1.0, spoke_ratio=0.5, t=0.25, u=0.75, center=np.zeros(2), start=0.0):
	points = star(n=n, r=r, spoke_ratio=spoke_ratio, center=center, start=start)
	result = []
	for i in range(0, len(points), 2):
		result += [
			npx.lerp(points[i], points[(i - 1) % len(points)], t),
			npx.lerp(points[i], points[i + 1], t),
			npx.lerp(points[i + 1], points[i], t),
			npx.lerp(points[i + 1], points[(i + 2) % len(points)], t),
		]
	return result

class radar_chart:
	def __init__(self, axis_count, step_count, radius, center=np.zeros(2)): #axes = spokes = radii
		self.axes = [[center, x] for x in npx.on_circle(axis_count, r=radius, center=center)]
		step = radius / step_count
		self.polygons = [npx.on_circle(axis_count, r=step * (i + 1), center=center) for i in range(step_count)]
	
	@property
	def axis_count(self): return len(self.axes)

	@property
	def step_count(self): return len(self.polygons)

	def data_point(self, axis, value): return npx.lerp(*self.axes[axis], float(value) / float(self.step_count))
	
	def data_polygon(self, values): return [self.data_point(i, x) for i, x in enumerate(values)]


class Mesh(points):	#):

	def __new__(cls, vertices=None, indices=None, uvs=None):
		n = 3 if vertices is None else np.asarray(vertices).shape[1]
		vertices = np.array(
			np.empty((0, n)) if vertices is None else vertices,
			dtype=float,
			copy=True
		).reshape(-1, n)

		obj = super().__new__(
			cls,
			vertices,
			indices=indices.copy() if indices is not None else [],
			uvs=uvs.copy() if uvs is not None else [],
			normals_interpolation='face_varying',
			uvs_interpolation='face_varying',
			colors=None,
			colors_interpolation='face_varying',
			double_sided=False,
			normals=None
		)
		return obj

	@property
	def vertices(self): return self[:]

	@vertices.setter
	def vertices(self, value):
		self[:] = value
	
	def face(self, i): return polyline(self.vertices[self.indices[i]], closed=True)

	@property
	def faces(self): return group([self.face(i) for i in range(len(self.indices))])

	@property
	def edges(self): return flatten([x.edges for x in self.faces])

	def edge_indices_of(self, face_index): return np.array([x for x in cl.List.aranges(self.indices[face_index], 2, cycle=True)])

	@property
	def edge_indices(self): return np.array([self.edge_indices_of(i) for i in range(len(self.indices))])

	def to_graph(self):
		result = graph(*self.vertices)
		result.add_edges(flatten(self.edges_indices))
		return result

	def to_obj(self, path):
		lines = [f"v {x} {y} {z}" for x, y, z in self.vertices]
	
		if self.uvs is not None and len(self.uvs) > 0:
			lines += [f"vt {u} {v}" for u, v in self.uvs]
	
		if self.normals is not None and len(self.normals) > 0:
			lines += [f"vn {x} {y} {z}" for x, y, z in self.normals]
	
		for fi, face in enumerate(self.indices):
			parts = []
	
			for j, vi in enumerate(face):
				uv_i = None
				normal_i = None
	
				if self.uvs is not None and len(self.uvs) > 0:
					uv_indices = getattr(self, 'face_uv_indices', None)
					uv_i = uv_indices[fi][j] if uv_indices else vi
	
				if self.normals is not None and len(self.normals) > 0:
					normal_indices = getattr(self, 'face_normal_indices', None)
					normal_i = normal_indices[fi][j] if normal_indices else vi
	
				if uv_i is not None and normal_i is not None:
					parts.append(f"{vi+1}/{uv_i+1}/{normal_i+1}")
				elif uv_i is not None:
					parts.append(f"{vi+1}/{uv_i+1}")
				elif normal_i is not None:
					parts.append(f"{vi+1}//{normal_i+1}")
				else:
					parts.append(str(vi+1))
	
			lines.append("f " + " ".join(parts))
	
		osx.write(path, '\n'.join(lines) + '\n')

	@staticmethod
	def from_obj(path):
		vertices = []
		uvs = []
		normals = []
		indices = []
		face_uv_indices = []
		face_normal_indices = []
	
		for line in osx.read(path).splitlines():
			line = line.strip()
	
			if not line or line.startswith('#'):
				continue
	
			if line.startswith('v '):
				_, x, y, z = line.split()[:4]
				vertices.append([float(x), float(y), float(z)])
	
			elif line.startswith('vt '):
				values = line.split()[1:]
				uvs.append([float(x) for x in values])
	
			elif line.startswith('vn '):
				_, x, y, z = line.split()[:4]
				normals.append([float(x), float(y), float(z)])
	
			elif line.startswith('f '):
				f = []
				uv_f = []
				normal_f = []
	
				for p in line.split()[1:]:
					tokens = p.split('/')
	
					vi = int(tokens[0])
					f.append(vi - 1 if vi > 0 else len(vertices) + vi)
	
					if len(tokens) > 1 and tokens[1]:
						ti = int(tokens[1])
						uv_f.append(ti - 1 if ti > 0 else len(uvs) + ti)
					else:
						uv_f.append(None)
	
					if len(tokens) > 2 and tokens[2]:
						ni = int(tokens[2])
						normal_f.append(ni - 1 if ni > 0 else len(normals) + ni)
					else:
						normal_f.append(None)
	
				indices.append(f)
				face_uv_indices.append(uv_f)
				face_normal_indices.append(normal_f)
	
		mesh = Mesh(vertices, indices, uvs)
		mesh.normals = normals
		mesh.face_uv_indices = face_uv_indices
		mesh.face_normal_indices = face_normal_indices
		return mesh

	
	def add_face(self, vertices):
		vertices = np.asarray(vertices, dtype=float).reshape(-1, self.shape[1])
		start_index = len(self)

		old_size = self.shape[0]
		new_size = old_size + len(vertices)

		self.resize((new_size, self.dim), refcheck=False)
		self[old_size:] = vertices

		self.indices.append(np.arange(start_index, new_size))
	
	def add_faces(self, faces):
		for x in faces:
			self.add_face(x)

	def extrude(self, dir, face_index, flip=True):
		f = self.face(face_index)
		self.add_face([x + dir for x in f])
		for x in f.edges:
			self.add_face([x[0], x[1], x[1] + dir, x[0] + dir])
		if flip:
			for i in range(len(self.indices) - 5, len(self.indices)):
				self.flip_normal(i)


	@property
	def pivot(self): return self.aabb.normalize_point(np.zeros(self.dim))

	@pivot.setter	#pivot is normalized
	def pivot(self, value): self.translate(-self.aabb.denormalize_point(value))

	def merge(meshes):
		vertices = []
		indices = []
	
		offset = 0
	
		for mesh in meshes:
			indices.extend(
				[[offset + i for i in x] for x in mesh.indices]
			)
	
			vertices.append(mesh.vertices)
			offset += len(mesh.vertices)
	
		vertices = np.concatenate(vertices)
	
		return Mesh(vertices, indices)

	def make_double_sided(mesh):
		mesh.indices += [list(reversed(x)) for x in mesh.indices]

	def flip_normal(mesh, i):
		mesh.indices[i] = list(reversed(mesh.indices[i]))

	def flip_normals(mesh):
		mesh.indices = [list(reversed(x)) for x in mesh.indices]

	def make_vertices_unique(self):
		result = Mesh()
		for x in self.faces:
			result.add_face(x)
		return result

	"""def face_normal(self, i):
		return self.face(i).normal
		pts = self.face(i)
		n = np.zeros(3)

		for i in range(len(pts)):
			p0 = pts[i]
			p1 = pts[(i + 1) % len(pts)]

			n[0] += (p0[1] - p1[1]) * (p0[2] + p1[2])
			n[1] += (p0[2] - p1[2]) * (p0[0] + p1[0])
			n[2] += (p0[0] - p1[0]) * (p0[1] + p1[1])

		return npx.normalize(n)"""

	@property
	def face_unit_normals(self):  # uniform
		return [x.unit_normal for x in self.faces]
	
	@property
	def face_normals(self):  # area-weighted
		return [x.normal for x in self.faces]
		#return [self.face_normal(i) for i in range(len(self.indices))]

	@property
	def normal(self):	#constant, one normal for the entire mesh
		fn = self.face_normals.sum(axis=0)
		l = np.linalg.norm(fn)
		return fn / l if l != 0 else fn

	@property
	def vertex_normals(self):	#vertex
		vcount = len(self.vertices)
		acc = np.zeros((vcount, 3))

		fnormals = self.face_normals

		for fi, f in enumerate(self.indices):
			for vi in f:
				acc[vi] += fnormals[fi]

		# normalize
		lengths = np.linalg.norm(acc, axis=1)
		lengths[lengths == 0] = 1.0
		return acc / lengths[:, None]

	@property
	def flat_corner_normals(self):	#face varying flat
		fnormals = self.face_normals
		return np.asarray([
			fnormals[fi]
			for fi, f in enumerate(self.indices)
			for _ in f
		])

	@property
	def smooth_corner_normals(self):	#face varying smooth
		vnormals = self.vertex_normals
		return np.asarray([
			vnormals[vi]
			for f in self.indices
			for vi in f
		])

	def to_node3d(self): return Node3D(children=[x.to_node3d() for x in self.faces])

	@property
	def surface_area(self): return sum(face.area for face in self.faces)
	
	def random_point_on_surface(self):
		faces = self.faces
		areas = np.array([face.area for face in faces])
	
		valid = np.isfinite(areas) & (areas > 0)
	
		if not valid.any():
			raise ValueError("Mesh has zero or invalid area")
	
		faces = [face for face, valid in zip(faces, valid) if valid]
		areas = areas[valid]
	
		index = np.random.choice(len(faces), p=areas / areas.sum())
	
		return faces[index].random_point()




class angle(points):	#list):

	@property
	def rays(self): return [line([self[1], self[0]]), line([self[1], self[2]])]

	@property
	def vectors(self): return np.array([x.vector for x in self.rays])

	@property
	def directions(self): return np.array([x.direction for x in self.rays])

	@property
	def size(self): return npx.angle(*self.vectors)

	@property
	def bisector(self): return npx.normalize(np.sum(self.directions, axis=0))

	def to_arc(self, radius):
		start, end = [math.atan2(x[1], x[0]) for x in self.directions]
		return circular_arc(self[1], radius, start, end)

	def round(self, r):	#r > 0
		half = self.size / 2.
		d = r / math.tan(half)
		p = [self[1] + x * d for x in self.directions]
		center = self[1] + self.bisector * (r / math.sin(half))
		start, end = [math.atan2(x[1] - center[1], x[0] - center[0]) for x in p]
		return circular_arc(center, r, start, end)


def orthonormal_frame(point, normal, reference=None):

	normal = np.asarray(normal, dtype=float)
	#normal /= np.linalg.norm(normal)	# Normal must be a normalized vector.

	if reference is None:
		reference = np.eye(3)[np.argmin(np.abs(normal))]

	u = np.array(reference, dtype=float, copy=True)
	u -= normal * np.dot(u, normal)
	u /= np.linalg.norm(u)

	v = np.cross(normal, u)

	basis = np.column_stack((u, v, normal))	# Local X = u, Y = v, Z = normal.

	node = Node3D(position=point)
	node.euler = quaternion.from_matrix(basis).to_euler()

	return node

class polyline(points, curve):

	def __new__(cls, input_array, closed=True):
		obj = super().__new__(cls, input_array, closed=closed)
		return obj

	@property
	def edges(p): return [line(x) for x in cl.List.aranges(p, 2, cycle=p.closed)]
	
	def edge(p, index): return line([p[index], p[(index + 1) % len(p)]])
	
	def vertex_angle(p, index): return angle(cl.List.arange(p, 3, start=index - 1))

	@property
	def vertex_angles(p): return [p.vertex_angle(i) for i in range(0 if p.closed else 1, len(p) - (0 if p.closed else 1))]

	@property
	def lengths(p): return np.array([x.length for x in p.edges])

	@property
	def perimeter(p): return sum(p.lengths)
	
	@property
	def dual(p): return polyline([x.midpoint for x in p.edges], closed=p.closed)	#midpoint polygon
	
	def get_point01(self, t):
		if not self.edges:
			return None
	
		t = np.clip(t, 0., 1.)
	
		p = self.perimeter
	
		if p == 0:
			return self[0]
	
		distance = t * p
	
		for x in self.edges:
			length = x.length
	
			if distance <= length:
				return x.get_point01(distance / length)
	
			distance -= length
	
		return self.edges[-1].get_point01(1.)

	def _subcurve(self, start, end):
	    v = np.concatenate(([0.], np.cumsum([x.length for x in self.edges])))
	    v /= v[-1]
	
	    points = [self.get_point01(start)]
	
	    indices = np.where((v[1:-1] > start) & (v[1:-1] < end))[0] + 1
	    points.extend(self[i] for i in indices)
	
	    points.append(self.get_point01(end))
	
	    closed = np.allclose(points[0], points[-1], atol=1e-6)
	
	    return polyline(points, closed=closed)

	
	def subdivide(p, n):
		result = []
		for x in p.edges:
			result += [npx.lerp(x[0], x[1], i / n) for i in range(n)]
		if not p.closed:
			result.append(p[-1])
		return polyline(result, closed=p.closed)

	def incident_edges(p, vertex):
		return [
			line(cl.List.arange(p, 2, start=i, cycle=True))
			for i in [vertex - 1, vertex]
			if p.closed or (0 <= i < len(p) - 1)
		]

	def neighbors(p, vertex):	#return vertex-adjacent vertices
		return [
			p[i % len(p)]
			for i in (vertex - 1, vertex + 1)
			if p.closed or (0 <= i < len(p))
		]
	
	@property
	def normals(p): return np.array([x.normal for x in p.edges])

	@property
	def vertex_normals(p):
		return np.array([npx.normalize(np.sum([x.normal for x in p.incident_edges(i)], axis=0)) for i in range(len(p))])

	@property
	def tangents(p):
		
		if len(p) < 2:
			raise ValueError("At least two points are required")

		if p.closed:
			d = np.roll(p, -1, axis=0) - np.roll(p, 1, axis=0)
		else:
			d = np.gradient(p, axis=0)

		return d / np.linalg.norm(d, axis=1, keepdims=True)
	#def tangents(p): return np.array([np.array([-x[1], x[0]]) for x in p.vertex_normals])

	@property
	def perpendicular_bisectors(p): return group([x.perpendicular_bisector for x in p.edges])

	def internal_angle_sum(n): return math.pi * (n - 2)

	@property
	def circumcenter(p): return line_line_intersection(*p.perpendicular_bisectors[:2])

	@property
	def circumcircle(v):

		center = v.circumcenter

		if center is None:
			return None

		return circle(center=center, radius=np.linalg.norm(center - v[0]))
	
	@property
	def shoelace(v): return sum([np.cross(*x) for x in v.edges])	#Shoelace formula
		
	@property
	def iscw(v): return v.shoelace < 0	#is clockwise

	@property
	def isacw(v): return v.shoelace > 0	#is anticlockwise

	@property
	def orientation(v): return np.sign(v.shoelace)	# Orientation: 1 = counterclockwise, -1 = clockwise, 0 = degenerate.

	def orient(v, sign): return v if v.orientation == sign else v[::-1]
	
	@property
	def area2d(v): return 0.5 * v.shoelace	#If the polygon is negatively oriented, then the result is negative

	@property
	def area(v):	#it works in any dimension
		return sum(x.area for x in v.triangles)

	@property
	def triangles(v): return group([triangle(v[i]) for i in v.triangulate()])
	
	@property
	def centroid(v):

		A = v.area
	
		if abs(A) < 1e-12:
			return v.vertex_centroid
	
		s = np.zeros_like(v[0])

		for x in v.edges:
			s += np.sum(x, axis=0) * np.cross(*x)
	
		return s / (6 * A)
	
	def scale(self, factor, pivot=None):
		if pivot is None:
			pivot = np.zeros_like(self[0])
		result = copy.deepcopy(self)
		result[:] = pivot + (self - pivot) * factor
		return result
	
	def line_intersection(p, line): return [mat.segment_line_intersection(x, line) for x in p.edges]

	def ray_intersection(p, ray): return [mat.segment_ray_intersection(x, ray) for x in p.edges]

	def segment_intersection(p, seg): return [mat.segment_segment_intersection(x, seg) for x in p.edges]



	"""def contains_point(vertices, point):
		ray = [point, point + np.array([1e6, 0])]	# Make a ray starting from the point → far to the right (for odd-even test)
		hits = polyline.ray_intersection(vertices, ray, closed=True)	# Count intersections between the ray and polygon edges
		return len([h for h in hits if h is not None]) % 2 == 1	# Odd number of hits → point is inside

	def contains_point(polygon, point):
		x, y = point
		inside = False
		n = len(polygon)
		for i in range(n):
			x0, y0 = polygon[i]
			x1, y1 = polygon[(i + 1) % n]
			# Check if point is within y bounds of the edge and to the left of it
			if (y0 > y) != (y1 > y):
				x_intersect = (x1 - x0) * (y - y0) / (y1 - y0 + 1e-12) + x0
				if x < x_intersect:
					inside = not inside
		return inside"""

	def contains_point(ring, p):
			inside = False
	
			for a, b in zip(ring, np.roll(ring, -1, axis=0)):
				if (a[1] > p[1]) != (b[1] > p[1]):
					x = a[0] + (p[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1])
	
					if p[0] < x:
						inside = not inside
	
			return inside
	
	def triangulate(v):
		n = len(v)
		if n < 3:
			return []
	
		indices = list(range(n))
		if v.iscw:
			indices.reverse()
	
		triangles = []
	
		while len(indices) > 3:
			found_ear = False
	
			for i in range(len(indices)):
				ti = [indices[(i + j) % len(indices)] for j in range(3)]
				t = v[ti]
	
				if not t.isacw:
					continue
	
				is_ear = True
				for j in indices:
					if j in ti:
						continue
					if polyline.contains_point(t, v[j]):
						is_ear = False
						break
	
				if is_ear:
					triangles.append(ti.copy())
					del indices[(i + 1) % len(indices)]
					found_ear = True
					break
	
			if not found_ear:
				break
	
		if len(indices) == 3:
			triangles.append(indices.copy())
	
		return triangles

	def expand2(self, amount): return self + self.vertex_normals * amount
	
	def expand(v, width):
		vertices = []
	
		angles = [x.size for x in v.vertex_angles]
	
		if not v.closed:
			angles = [math.pi] + angles + [math.pi]
	
		for i, normal in enumerate(v.vertex_normals):
			s = math.sin(angles[i] / 2)
	
			if abs(s) < 1e-9:
				raise ValueError("Invalid vertex angle.")
	
			vertices.append(v[i] + normal * (width / s))
	
		result = copy.deepcopy(v)
		result[:] = vertices
	
		return result

	
	def to_stroke(v, width, align=0.5, join='miter', cap='butt'):	#join in ['bevel', 'butt', 'miter'], cap in ['butt', 'square']
		if v.closed:
			if np.allclose(v[0], v[-1]):
				v = v[:-1]
		else:
			if cap == 'square':
				v = polyline(v)
				v[0] += npx.normalize(v[0] - v[1]) * width * 0.5
				v[-1] += npx.normalize(v[-1] - v[-2]) * width * 0.5
		result = []
		if join == 'bevel':
			for x in v.edges:
				normal = polyline.normal(x, outward=True)
				result.append(x[0] + normal * width * (1.0 - align))
				result.append(x[1] + normal * width * (1.0 - align))
				result.insert(0, x[0] - normal * width * align)
				result.insert(0, x[1] - normal * width * align)
		elif join == 'butt':
			for i, x in enumerate(v.vertex_normals):
				result.append(v[i] + x * width * (1.0 - align))
				result.insert(0, v[i] - x * width * align)
		elif join == 'miter':
			angles = [x.size for x in v.vertex_angles]
			if not v.closed:
				angles = [math.pi] + angles + [math.pi]
			for i, x in enumerate(v.vertex_normals):
				s = math.sin(angles[i] / 2)
				result.append(v[i] + x * (width * (1.0 - align)) / s)
				result.insert(0, v[i] - (x * width * align) / s)
		if v.closed:
				mid = len(result) // 2
				#print(result, mid, result[mid - 1])
				return polyline([result[mid - 1]] + result + [result[mid]])
		else: return polyline(result)

	def rotate_around(p, angle, center=np.zeros(2)): return polyline([npx.rotate_around(x, angle, center) for x in p], closed=p.closed)

	def from_vectors(v, axis=None, start=np.zeros(2)):	#concatenation of n vectors (or edges) end-to-end starting from start
		result = np.array(v, copy=True)
	
		if axis is None:
			result = np.cumsum(result, axis=0)
			result += start
		else:
			result[:, axis] = np.cumsum(result[:, axis])
			result[:, axis] += start[axis]
	
		return polyline(result)

	def to_vectors(v, axis=None, start=np.zeros(2)):
		result = np.empty_like(v)
	
		if axis is None:
			result[0] = v[0] - start
			result[1:] = v[1:] - v[:-1]
		else:
			result[:] = v
			result[0, axis] -= start[axis]
			result[1:, axis] -= v[:-1, axis]
	
		return polyline(result)
	


	"""def clip(p1, p2):  # split the edges of polyline p1 wherever they intersect edges of polyline p2
		result = []
		for edge in p1.edges:
			result.append(edge[0])
			points = []
			for y in p2.edges:
				inter = segment_segment_intersection(edge, y)
				if inter is None:
					continue
				# Flatten: if it's a segment (2 points), treat both as intersection points
				if isinstance(inter, np.ndarray) and inter.shape[0] == 2 and inter.ndim == 2:
					points.extend(inter)
				else:
					points.append(inter)
			# Ignore points equal to endpoints of current edge
			points = [p for p in points if not any(np.array_equal(p, v) for v in edge)]
			# Sort by distance from edge[0] and append
			if points:
				result.extend(sort_by_distance(points, edge[0]))
		return polyline(result, closed=p1.closed)"""

	def clip(p1, p2, epsilon=1e-9):

		result = []

		for edge in p1.edges:
	
			a, b = edge
			direction = b - a
			length_sq = np.dot(direction, direction)
	
			if length_sq < epsilon:
				continue
	
			points = [a]
	
			for other in p2.edges:
	
				inter = segment_segment_intersection(edge, other)
	
				if inter is None:
					continue
	
				inter = np.asarray(inter, dtype=float)
	
				if inter.ndim == 1:
					inter = [inter]
	
				for p in inter:
	
					t = np.dot(p - a, direction) / length_sq
	
					if epsilon < t < 1 - epsilon:
						points.append(p)
	
			points.sort(
				key=lambda p: np.dot(p - a, direction) / length_sq
			)
	
			for p in points:
				if not any(np.allclose(p, q, atol=epsilon) for q in result[-1:]):
					result.append(p)
	
		return polyline(result, closed=p1.closed)

	def simplify(self):	# remove points that lie exactly on the line between their neighbors
		result = [x for i, x in enumerate(self) if not point_on_segment(self.neighbors(i), x)]
		#print(len(result))
		return result

	"""def to_node3d(polygon):
		vertices = np.asarray(polygon, dtype=float)
	
		# Centroid
		centroid = vertices.mean(axis=0)
	
		# Find the polygon normal using Newell's method
		normal = np.zeros(3)
		for a, b in zip(vertices, np.roll(vertices, -1, axis=0)):
			normal += np.cross(a - centroid, b - centroid)
	
		normal /= np.linalg.norm(normal)
	
		# Build an orthonormal basis in the polygon's plane
		u = vertices[1] - vertices[0]
		u -= normal * np.dot(u, normal)
		u /= np.linalg.norm(u)
		v = np.cross(normal, u)
	
		# Project vertices into 2D coordinates centered at (0, 0)
		relative = vertices - centroid
		vertices_2d = np.column_stack((relative @ u, relative @ v))
	
		basis = np.column_stack((u, v, normal))	# Rotation matrix: local X, Y, Z axes in world space
	
		node = Node3D(position=centroid)
		node.euler = quaternion.from_matrix(basis).to_euler()	# Convert rotation matrix to Euler angles
		node.shape = polyline(vertices_2d, closed=True)	#vertices_2d[::-1], closed=True)	#reversed
	
		return node"""

	@property
	def normal(vertices):  # Newell's method
		normal = np.zeros(3)
	
		for a, b in zip(vertices, np.roll(vertices, -1, axis=0)):
			normal += np.cross(a, b)
	
		return normal
	
	@property
	def unit_normal(vertices):
		return vertices.normal / np.linalg.norm(vertices.normal)
	
	@property
	def orthonormal_frame(self):
		return orthonormal_frame(self.mean(axis=0), self.unit_normal, reference=self[1] - self[0])

	def to_node3d(polygon):
		node = polygon.orthonormal_frame
		node.shape = polygon.to_2d(centered=True)	# Project vertices into 2D coordinates centered at (0, 0)
		return node
	
	def round(self, radii=.5):
		angles = self.vertex_angles
	
		if isinstance(radii, Number):
			radii = [radii] * len(angles)
	
		result = []
	
		for r, angle in zip(radii, angles):
			result.append(angle.round(r) if r > 0 else np.asarray(angle[1]))
	
		if not self.closed:
			result = [self[0], *result, self[-1]]
	
		return result

	def random_point(vertices):
		vertices = np.asarray(vertices, dtype=float)
		indices = np.asarray(vertices.triangulate(), dtype=int)
	
		faces = vertices[indices]
		areas = np.array([triangle(face).area for face in faces])
	
		valid = np.isfinite(areas) & (areas > 0)
	
		if not valid.any():
			raise ValueError("Polygon has zero or invalid area")
	
		faces = faces[valid]
		areas = areas[valid]
	
		index = np.random.choice(len(faces), p=areas / areas.sum())
	
		return triangle(faces[index]).random_point()

	def remove_duplicates(self):	#remove consecutive duplicates
		if len(self) < 2:
			return self
	
		mask = np.ones(len(self), dtype=bool)
		mask[1:] = np.any(self[1:] != self[:-1], axis=1)
	
		points = self[mask]
		self.resize(points.shape, refcheck=False)
		self[:] = points
	
		return self

	#Ear clipping triangulates a polygon. Delaunay triangulates a point set.
	
	def delaunay_triangulation(vertices, epsilon=1e-12):	#"Vertices must not be collinear or degenerate."
	
		vertices = np.asarray(vertices, dtype=float)
		n = len(vertices)
	
		if n < 3:
			return []
	
		# Remove duplicate vertices
		_, indices = np.unique(vertices, axis=0, return_index=True)
		indices = np.sort(indices)
	
		original = indices
		vertices = vertices[indices]
		n = len(vertices)
	
		if n < 3:
			return []
	
		# Super triangle
		minimum = vertices.min(axis=0)
		maximum = vertices.max(axis=0)
	
		center = (minimum + maximum) / 2
		delta = np.max(maximum - minimum)
	
		if delta < epsilon:
			return []
	
		points = np.vstack((
			vertices,
			center + np.array([
				[-20 * delta, -delta],
				[0, 20 * delta],
				[20 * delta, -delta]
			])
		))
	
		triangles = [(n, n + 1, n + 2)]
	
		# Bowyer-Watson
		for i in range(n):
	
			p = points[i]
			bad = []
	
			for triangle in triangles:
	
				circle = polyline(points[list(triangle)], closed=True).circumcircle
	
				if circle is None:
					continue
	
				distance = np.linalg.norm(p - circle.center)
	
				if distance < circle.radius - epsilon * delta:	#points exactly on the circumference don't automatically invalidate a triangle
					bad.append(triangle)
	
			# Find cavity boundary
			edges = {}
	
			for triangle in bad:
	
				for j in range(3):
	
					a = triangle[j]
					b = triangle[(j + 1) % 3]
	
					edge = tuple(sorted((a, b)))
					edges[edge] = edges.get(edge, 0) + 1
	
			triangles = [t for t in triangles if t not in bad]
	
			for edge, count in edges.items():
	
				if count != 1:
					continue
	
				a, b = edge
	
				cross = polyline([points[a], points[b], p], closed=True).shoelace
				if cross < 0:
					a, b = b, a
	
				if abs(cross) > epsilon * delta**2:	#skip triangles whose area is effectively zero
					triangles.append((a, b, i))
	
		# Remove super triangle and restore original indices
		return [
			[ int(original[i]) for i in triangle ]
			for triangle in triangles
			if all(i < n for i in triangle)
		]

	def constrained_delaunay_triangulation(polygon, epsilon=1e-12):
	
		vertices = np.asarray(polygon, dtype=float)
		unique, inverse = np.unique(vertices, axis=0, return_inverse=True)
	
		triangles = [
			tuple(inverse[list(t)])
			for t in polyline(vertices, closed=True).triangulate()
		]
	
		constraints = {
			tuple(sorted((inverse[i], inverse[(i + 1) % len(vertices)])))
			for i in range(len(vertices))
		}
	
		def cross(a, b, c): return polyline(unique[[a, b, c]], closed=True).shoelace
	
		while True:
	
			edges = {}
	
			for i, t in enumerate(triangles):
				for a, b in zip(t, t[1:] + t[:1]):
					edges.setdefault(tuple(sorted((a, b))), []).append(i)
	
			for (a, b), adjacent in edges.items():
	
				if (a, b) in constraints or len(adjacent) != 2:
					continue
	
				i, j = adjacent
				c = next(x for x in triangles[i] if x not in (a, b))
				d = next(x for x in triangles[j] if x not in (a, b))
	
				if cross(a, b, c) * cross(a, b, d) >= 0:
					continue
	
				if cross(c, d, a) * cross(c, d, b) >= 0:
					continue
	
				if cross(a, b, c) < 0:
					c, d = d, c
	
				if polyline(unique[[a, b, c]], closed=True).circumcircle.contains_point(unique[d]):
					continue
	
				triangles[i] = (c, d, a)
				triangles[j] = (d, c, b)
				break
	
			else:
				break
	
		return triangles

	def delaunay_triangles(v, epsilon=1e-9):
		v = polyline(v, closed=True)
		return group([v[i] for i in v.delaunay_triangulation(epsilon)])

	def constrained_delaunay_triangles(v, epsilon=1e-9):
		unique = np.unique(v, axis=0)
	
		return group([
			polyline(unique[list(t)], closed=True)
			for t in v.constrained_delaunay_triangulation(epsilon)
		])

	def to_2d(self, centered=False):	# Projects a planar polygon from N dimensions into 2D while preserving its shape.

		origin = self[0]
		
		edges = self[1:] - origin	# Find two independent directions in the polygon.
	
		u = edges[0]
		u /= np.linalg.norm(u)
	
		v = next(
			edge - np.dot(edge, u) * u
			for edge in edges[1:]
			if np.linalg.norm(edge - np.dot(edge, u) * u) > 1e-12
		)
	
		v /= np.linalg.norm(v)
	
		points = self - origin	# Project onto the 2D basis.

		points = np.column_stack((points @ u, points @ v))

		if centered:
			points -= points.mean(axis=0)
		
		return polyline(points, closed=True)


class polygon:
	def internal_angle(n): return polyline.internal_angle_sum(n) / n

	#a = apothem, r = radius, s = side
	def r2a(n): return math.cos(math.pi / n)
	def r2s(n): return 2 * math.sin(math.pi / n)
	def a2s(n): return 2 * math.tan(math.pi / n)


class triangle(polyline):
	@property
	def angle_bisectors(v): return group([line([x[1], line_line_intersection(line([x[1], x[1] + x.bisector]), line(x[[0, 2]]))]) for x in v.vertex_angles])

	@property
	def altitudes(v): return group([line([x[1], project_point_on_line(x[1], line(x[[0, 2]]))]) for x in v.vertex_angles])

	@property
	def medians(v): return group([line([x[1], line(x[[0, 2]]).midpoint]) for x in v.vertex_angles])

	@property
	def incenter(v): return line_line_intersection(*v.angle_bisectors[:2])

	@property
	def orthocenter(v): return line_line_intersection(*v.altitudes[:2])

	def random_point(v):	# it works in any dimension
		a, b, c = v

		u, v = np.random.random(2)
		s = np.sqrt(u)

		return (1 - s) * a + s * (1 - v) * b + s * v * c

	@property
	def area(vertices):	# it works in any dimension
		edges = vertices[1:] - vertices[0]
		gram = edges @ edges.T
		return np.sqrt(max(0, np.linalg.det(gram))) / 2


class bezier(points, curve):
	
	#def get_point(p, t):
	def get_point01(p, t):
		# Recursive Bézier evaluation (De Casteljau's algorithm)
		if len(p) == 1:
			return p[0]
		else:
			return (1 - t) * bezier.get_point01(p[:-1], t) + t * bezier.get_point01(p[1:], t)
			#return (1 - t) * bezier.get_point(p[:-1], t) + t * bezier.get_point(p[1:], t)

		"""#Evaluate a Bézier curve at parameter t using Bernstein basis.
		n = len(points) - 1
		points = np.array(points)
		point = np.zeros_like(points[0])
		for i in range(n + 1):
			binom = np.math.comb(n, i)
			point += binom * ((1 - t) ** (n - i)) * (t ** i) * points[i]
		return point"""
	
	def get_derivative(p, t):
		# Derivative of Bézier curve (based on differences between control points)
		n = len(p) - 1
		if n < 1:
			raise ValueError("Need at least two points for a derivative")
		derivative_points = [n * (p[i + 1] - p[i]) for i in range(n)]
		return get_point(t, *derivative_points)


class polybezier(points):	#composite Bézier curve or Bézier spline

	def __new__(cls, input_array, endpoints=None, closed=False):
		obj = super().__new__(cls, input_array, closed=closed, endpoints=list(range(len(input_array))) if endpoints is None else endpoints)
		return obj
	
	def get_endpoints(self): return polyline([self[i] for i in self.endpoints], closed=self.closed)
	
	@property
	def curves(self):
		result = []
		for i in range(len(self.endpoints) - 1):
			result.append(self[self.endpoints[i] : self.endpoints[i+1]+1])
		# last curve
		if self.closed:
			result.append(np.concatenate([self[self.endpoints[-1]:], self[:self.endpoints[0]]]))
		return [bezier(x) for x in result]

	def sample_by_size(p, size, resolution=100):
		curves = [x.sample_by_size(size, resolution=resolution) for x in p.curves]
		parts = []
		for c in curves:
			#print(c)
			parts.append(c[:-1])
		if not p.closed:	# add last point if open path
			parts.append(curves[-1][-1:])
		return polyline(np.vstack(parts), closed=p.closed)
	
	def d_coordinates(self, closed=True):
		result = []
		result.append(self[self.endpoints[0]:self.endpoints[0]+1])	# first command parameters
		for i in range(len(self.endpoints) - 1):	# middle command parameters
			result.append(self[self.endpoints[i]+1 : self.endpoints[i+1]+1])
		# last command parameters
		if closed:
			result.append(np.concatenate([self[self.endpoints[-1] + 1:], self[:self.endpoints[0] + 1]]))
		return result

	def d(self):
		d = ''
		for x in self.d_coordinates():
			d += 'MQC'[len(x) - 1]
			d += ' ' + ' '.join([str(y) for y in x.flatten()]) + ' '
		#print(d)
		return d

def smooth_control_points(p, index, extents=10):
	angle = p.vertex_angle(index)
	rot = (math.pi - angle.size()) * 0.5
	cp = npx.normalize(npx.rotate(angle.vectors()[0], rot)) * extents
	cp2 = npx.normalize(npx.rotate(angle.vectors()[1], -rot)) * extents	
	return [cp, cp2]

def smooth_polyline(p, extents=10, closed=True):
	points = []
	endpoints = []
	cps = [smooth_control_points(p, i, extents=extents) for i in range(len(p))]
	for i in range(len(p) - (0 if closed else 1)):
		j = (i + 1) % len(p)
		points += [p[i], cps[i][1] + p[i], cps[j][0] + p[j]]
		endpoints += [3 * i]
	if not closed:
		points.append(p[-1])
		endpoints.append(3 * (len(p) - 1))
	return bezier(points, endpoints)




def prism_laterals(count, start_index1=0, start_index2=None): #closed
	start_index2 = start_index1 + count if start_index2 is None else start_index2
	return [[start_index1 + i, start_index1 + (i + 1) % count, start_index2 + (i + 1) % count, start_index2 + i] for i in range(count)]

def pyramid_laterals(count, start_index=0, apex=None):
	apex = start_index + count if apex is None else apex
	return [[start_index + i, start_index + (i + 1) % count, apex] for i in range(count)]

def antiprism_laterals(count, start_index1=0, start_index2=None): #closed
	start_index2 = start_index1 + count if start_index2 is None else start_index2
	result = [[start_index1 + i, start_index1 + (i + 1) % count, start_index2 + i] for i in range(count)]
	result += [[start_index1 + (i + 1) % count, start_index2 + (i + 1) % count, start_index2 + i] for i in range(count)]
	return result


from numbers import Number

def enlongated(*primitives, r=1, height=1, gyro=False, start_angle=None):
	if isinstance(height, Number):
		height = [height] * (len(primitives) - 1)
	start_angle = [0] * len(primitives) if start_angle is None else start_angle
	vertices = []
	for i, x in enumerate(primitives):
		if x > 1:
			vertices += [np.array([y[0], sum(height[:i], start=0), y[1]]) for y in on_circle(x, r=r, start=(math.pi/x) * start_angle[i])]
		else:
			vertices.append(np.array([0, sum(height[:i], start=0), 0]))
	#return vertices, enlongated_faces(*primitives, gyro=gyro)
	return Mesh(vertices, enlongated_faces(*primitives, gyro=gyro))

def enlongated_faces(*primitives, gyro=False): #primitives contains only n or 1
	result = []
	if primitives[0] > 1:
		result.append(list(range(primitives[0])))
	start_index = 0
	for i in range(len(primitives) - 1):
		m, n = primitives[i], primitives[i+1]
		if m > 1 and n > 1:
			result += antiprism_laterals(m, start_index) if gyro else prism_laterals(m, start_index)
		elif m == 1:
			result += pyramid_laterals(n, start_index + 1, start_index)
		else:
			result += pyramid_laterals(m, start_index, start_index + m)
		start_index += m
	if primitives[-1] > 1:
		result.append(list(range(start_index, start_index + primitives[-1])))
	#print(result)
	return result

def prism(count, r=1, height=1): return enlongated(count, count, r=r, height=height)

def pyramid(count, r=1, height=1): return enlongated(count, 1, r=r, height=height)

def bipyramid(count, r=1, height=1): return enlongated(1, count, 1, r=r, height=height)

def antiprism(count, r=1, height=1): return enlongated(count, count, r=r, height=height, gyro=True, start_angle=[0,1])

def elongated_pyramid(count, r=1, height=1): return enlongated(count, count, 1, r=r, height=height)

def elongated_bipyramid(count, r=1, height=1): return enlongated(1, count, count, 1, r=r, height=height)

def gyroelongated_pyramid(count, r=1, height=1): return enlongated(count, count, 1, r=r, height=height, gyro=True, start_angle=[0,1,0])

def gyroelongated_bipyramid(count, r=1, height=1): return enlongated(1, count, count, 1, r=r, height=height, gyro=True, start_angle=[0,0,1,0])

def ring(count, r=1, R=2, height=1):
	vertices = [np.array([pt[0], h, pt[1]]) for radius, h in product([r, R], [0, height]) for pt in on_circle(count, r=radius)]
	indices = []
	for a, b in [(0, 1), (0, 2), (1, 3), (2, 3)]:
		indices += prism_laterals(count, start_index1=count * a, start_index2=count * b)
	return Mesh(vertices, indices)

def randomize2(vertices, r=.1): return [npx.random_in_circle(r) + x for x in vertices]

def randomize3(vertices, r=.1): return [npx.random_in_sphere(r) + x for x in vertices]


def conic_sort(edges):
	return sorted(edges, key=lambda e: npx.angle2(npx.ei(0.0, 2), e.vector))

def sort_by_angle(self, clockwise=False):
	v = np.asarray(self)
	c = v.mean(axis=0)
	a = np.arctan2(v[:,1] - c[1], v[:,0] - c[0])
	i = np.argsort(a)
	return v[i[::-1] if clockwise else i]

def sort_by_distance(self, point, reverse=False):
	p = np.asarray(self)
	d = ((p - point)**2).sum(1)
	i = np.argsort(d)
	return p[i[::-1] if reverse else i]




def incident_edges(point, edges, eps=1e-9):
	return [e for e in edges if any(np.linalg.norm(v - point) <= eps for v in e)]

def angle_vector_plane(v, p1, p2):	#p1 and p2 are vectors that define the plane
	n = np.cross(p1, p2)	# Plane normal via cross product
	v_norm = v / np.linalg.norm(v)	# Normalize normal and vector
	n_norm = n / np.linalg.norm(n)
	angle_to_normal = np.arccos(np.clip(np.dot(v_norm, n_norm), -1.0, 1.0))	# Angle between v and plane normal (in radians)
	angle_to_plane = np.pi / 2 - angle_to_normal	# Angle between vector and plane
	return angle_to_plane	# return in radians


class group(list, shape):
	def __init__(self, items=None):
		super().__init__(items or [])
		self.attrib = {}
	
	@property
	def dim(self): return self[0].dim

	@property
	def aabb(self):
		return aabb([x.aabb for x in self])

	@aabb.setter
	def aabb(self, value):
		current = self.aabb
	
		for x in self:
			x.aabb = value.denormalize_rect(current.normalize_rect(x.aabb))
	
	@property
	def local_aabb(self): return aabb([x.local_aabb for x in self])

	@property
	def global_aabb(self): return aabb([x.global_aabb for x in self])

	@global_aabb.setter
	def global_aabb(self, value):
		shape.global_aabb.fset(self, value)

	@local_aabb.setter
	def local_aabb(self, value):
		shape.local_aabb.fset(self, value)

	def remove_if(self, cond):
		for i in range(len(self) - 1, -1, -1):
			x = self[i]

			if cond(x):
				self.pop(i)
			elif isinstance(x, group):
				x.remove_if(cond)

	def remove_empty_groups(self):
		for i in range(len(self) - 1, -1, -1):
			x = self[i]
	
			if isinstance(x, group):
				x.remove_empty_groups()
	
				if not x:
					self.pop(i)

	def set_children(self, **kwargs):	# Set attributes on each child using a function, an indexed collection, or a shared value.
		for i, x in enumerate(self):
			for k, v in kwargs.items():
				if callable(v):	# Use the function result for each child.
					x.set(**{k: v(i)})
				elif isinstance(v, (list, tuple)):	# Use the corresponding collection element.
					x.set(**{k: v[i]})
				else:	# Apply the same value to every child.
					x.set(**{k: v})
		return self

	def _apply(self, method, *args):
		result = type(self)(
			getattr(child, method)(*args)
			for child in self
		)
		result.attrib = self.attrib.copy()
		return result
	
	def __add__(self, value):
		return self._apply('__add__', value)
	
	def __mul__(self, value):
		return self._apply('__mul__', value)
	
	#def apply_matrix(self, matrix):
	#	return self._apply('apply_matrix', matrix)

	def apply_matrix(self, matrix):
		result = type(self)()
	
		for child in self:
			child_matrix = matrix @ child.xform.matrix
			transformed = child.apply_matrix(child_matrix)
			result.append(transformed)
	
		return result

class path(group, curve):
	def __init__(self, items=None, closed=False):
		super().__init__(items or [])
		self.closed = closed

	@property
	def last_point(self):
		if not self:
			return None

		item = self[-1]

		if isinstance(item, np.ndarray) and item.ndim == 1:
			return item
		elif isinstance(item, curve):
			return item.get_point01(1.)

		raise TypeError(f'Unsupported path item: {type(item).__name__}')

	def line_to(self, v):
		self.append(line([self.last_point, v]))
		return self

	def line_by(self, v):
		return self.line_to(self.last_point + v)

	def bezier_to(self, *v):
		self.append(bezier([self.last_point, *v]))
		return self

	def close(self):
		self.closed = True
		return self

	def get_point01(self, t):
	
		if not self:
			raise ValueError('Cannot evaluate an empty path.')
	
		t = np.clip(t, 0.0, 1.0)
	
		segments = []
	
		for item in self:
	
			if isinstance(item, np.ndarray) and item.ndim == 1:
				start = self.last_point if not segments else segments[-1][2]
				end = item
	
				if start is None:
					continue
	
				segments.append((
					line([start, end]),
					start,
					end,
				))
	
			elif isinstance(item, curve):
	
				start = item.get_point01(0.0)
				end = item.get_point01(1.0)
	
				if segments:
					previous_end = segments[-1][2]
	
					if not np.allclose(previous_end, start):
						segments.append((
							line([previous_end, start]),
							previous_end,
							start,
						))
	
				segments.append((item, start, end))
	
			else:
				raise TypeError(
					f'Unsupported path item: {type(item).__name__}'
				)
	
		# Close the path.
		if self.closed and segments:
			start = segments[0][1]
			end = segments[-1][2]
	
			if not np.allclose(end, start):
				segments.append((
					line([end, start]),
					end,
					start,
				))
	
		if not segments:
			raise ValueError('Path contains no valid segments.')
	
		# Calculate segment lengths.
		lengths = np.array([
			segment[0].approx_length(100)
			for segment in segments
		], dtype=float)
	
		total_length = lengths.sum()
	
		if total_length <= 0:
			return segments[0][1].copy()
	
		# Find the segment corresponding to t.
		distance = t * total_length
	
		for segment, length in zip(segments, lengths):
	
			if distance <= length or length == lengths[-1]:
				local_t = distance / length if length > 0 else 0.0
	
				return segment[0].get_point01(
					np.clip(local_t, 0.0, 1.0)
				)
	
			distance -= length
	
		return segments[-1][0].get_point01(1.0)
	
	def sample(self, steps=100):
		p = []
		for item in self:
			if isinstance(item, np.ndarray) and item.ndim == 1:
				if len(p) < 1 or np.allclose(p[-1], item):
					p.append(item)
			elif isinstance(item, curve):
				if isinstance(item, (line, polyline)):
					p2 = item
				else:
					p2 = item.sample(steps=steps)
				if len(p) < 1 or np.allclose(p[-1], p2[0]):
					p.append(p2[0])
				p.extend(p2[1:])	
			else:
				raise TypeError(
					f'Unsupported path item: {type(item).__name__}'
				)
		#print(p)
		return polyline(p, closed=self.closed)

	@property
	def vertices(self):
		return polyline([p for x in self for p in (x.get_point01(0), x.get_point01(1))], closed=self.closed)


def distribute(arr, axis=0, align=.5, gap=0.0):
	for i in range(1, len(arr)):
		pos = arr[i - 1].aabb.denormalize_point(np.array([1, float(align)])[[axis, 1 - axis]]) + npx.ei(axis, 2) * float(gap)
		arr[i].aabb = arr[i].aabb.set_position(pivot = np.array([0, float(align)])[[axis, 1 - axis]], value = pos)

def rects(offset, sizes, axis=0, align=0.5, gap=0.0):
	dim = len(sizes[0])
	result = group([rect(np.zeros(dim), x) for x in sizes])
	result[0].min = offset
	#print(offset)
	distribute(result, axis=axis, align=align, gap=gap)
	return result


# ------------------- Point-on checks -------------------
def point_on_line(line, point, tol=1e-12):
    a, b = line
    return npx.collinear(b - a, point - a, tol)

def point_on_ray(ray, point, tol=1e-12):
    a, b = ray
    v = b - a
    return npx.collinear(v, point - a, tol) and np.dot(point - a, v) >= -tol

def point_on_segment(segment, point, tol=1e-12):
    a, b = segment
    v = b - a
    return npx.collinear(v, point - a, tol) and np.dot(point - a, v) >= -tol and np.dot(point - b, v) <= tol


def circle_circle_intersection(c0, c1, tol=1e-9):
	"""
	Compute intersection points between two circle objects.

	Returns:
		None  -> no intersection
		[]    -> coincident circles (infinite intersections)
		[p]   -> tangent (one point)
		[p1, p2] -> two intersection points (numpy arrays)
	"""

	p0 = c0.center
	p1 = c1.center
	r0 = c0.radius
	r1 = c1.radius

	d = np.linalg.norm(p1 - p0)

	# No intersection
	if d > r0 + r1 + tol:
		return None

	# One inside the other
	if d < abs(r0 - r1) - tol:
		return None

	# Coincident circles
	if d < tol and abs(r0 - r1) < tol:
		return []

	# Distance from p0 to midpoint
	a = (r0**2 - r1**2 + d**2) / (2*d)

	# Height from midpoint to intersections
	h_sq = r0**2 - a**2
	h_sq = max(h_sq, 0.0)
	h = np.sqrt(h_sq)

	# Midpoint
	midpoint = p0 + a * (p1 - p0) / d

	# Perpendicular direction
	perp = np.array([-(p1 - p0)[1], (p1 - p0)[0]]) / d

	p_int1 = midpoint + h * perp
	p_int2 = midpoint - h * perp

	if h < tol:
		return [p_int1]  # tangent

	return [p_int1, p_int2]


def circle_line_intersection(c, l, tol=1e-9):
	"""
	Intersection between circle and line segment.

	c : circle instance
	l   : line instance (shape (2,2))

	Returns:
		None
		[p]
		[p1, p2]
	"""

	C = c.center
	r = c.radius

	P0 = np.array(l[0], dtype=float)
	P1 = np.array(l[1], dtype=float)

	d = P1 - P0          # direction vector
	f = P0 - C           # vector from circle center to line start

	a = np.dot(d, d)
	b = 2 * np.dot(f, d)
	c = np.dot(f, f) - r**2

	discriminant = b**2 - 4*a*c

	if discriminant < -tol:
		return None

	discriminant = max(discriminant, 0.0)
	sqrt_disc = np.sqrt(discriminant)

	t1 = (-b - sqrt_disc) / (2*a)
	t2 = (-b + sqrt_disc) / (2*a)

	points = []

	# Check if intersection is within segment [0,1]
	if 0 - tol <= t1 <= 1 + tol:
		points.append(P0 + t1 * d)

	if 0 - tol <= t2 <= 1 + tol and discriminant > tol:
		points.append(P0 + t2 * d)

	if not points:
		return None

	return points


def line_line_intersection(a, b, tol=1e-12):
    """
    Compute intersection of two N-dimensional lines.
    Returns:
        - copy of a if lines coincide
        - None if lines are parallel but separate
        - intersection point if lines intersect at a single point
    """
    if line.coincide(a, b, tol):
        return a.copy()  # lines are the same

    if npx.collinear(a.vector, b.vector, tol):
        return None  # parallel but separate

    # Solve a + t * va = b + s * vb
    va = np.asarray(a.vector)
    vb = np.asarray(b.vector)
    p1 = np.asarray(a[0])
    p2 = np.asarray(b[0])

    # Build matrix to solve: t*va - s*vb = p2 - p1
    A = np.column_stack((va, -vb))
    bvec = p2 - p1

    # Use least squares (works in any dimension)
    sol, residuals, rank, _ = np.linalg.lstsq(A, bvec, rcond=None)

    # If residual is large, no intersection
    if residuals.size > 0 and residuals[0] > tol:
        return None

    t = sol[0]
    intersection_point = p1 + t * va
    return intersection_point

# ------------------- Generic clip function -------------------
"""def clip_coincident(base, points, check_func):
    #Return overlapping part of coincident objects (line/ray/segment).
    inside = [p for p in points if check_func(base, p)]
    if not inside:
        return None
    # Single point or multiple points
    return inside[0] if len(inside) == 1 else np.array([min(inside, key=lambda x: tuple(x)),
                                                       max(inside, key=lambda x: tuple(x))])"""

def clip_coincident(base, points, check_func):

	a, b = base
	d = b - a

	inside = [p for p in points if check_func(base, p)]

	if not inside:
		return None

	inside.sort(key=lambda p: np.dot(p - a, d))

	if len(inside) == 1:
		return inside[0]

	return np.array([inside[0], inside[-1]])


# ------------------- Generic intersection function -------------------
def line_subsets_intersection(obj1, obj2, point_check1, point_check2=None, tol=1e-12):
    """
    Generic intersection between any two 1D objects (line, ray, segment)
    point_check1: check function for obj1
    point_check2: check function for obj2 (defaults to point_check1)
    """
    if point_check2 is None:
        point_check2 = point_check1

    inter = line_line_intersection(obj1, obj2, tol)
    if inter is None:
        return None

    # Coincident case
    if isinstance(inter, np.ndarray) and inter.shape == np.asarray(obj1).shape:
        return clip_coincident(obj1, obj2, point_check1)

    # Single point case
    if point_check1(obj1, inter) and point_check2(obj2, inter):
        return inter
    return None

# ------------------- Specific intersections -------------------
line_ray_intersection     = lambda line, ray, tol=1e-12: line_subsets_intersection(line, ray, point_on_ray)
line_segment_intersection = lambda line, seg, tol=1e-12: line_subsets_intersection(line, seg, point_on_segment)
ray_ray_intersection      = lambda r1, r2, tol=1e-12: line_subsets_intersection(r1, r2, point_on_ray)
ray_segment_intersection  = lambda ray, seg, tol=1e-12: line_subsets_intersection(ray, seg, point_on_ray, point_on_segment)
segment_segment_intersection = lambda s1, s2, tol=1e-12: line_subsets_intersection(s1, s2, point_on_segment)

def project_point_on_line(p, l):	#Project point p onto the line defined by points a and b.
	return l[0] + npx.project(p - l[0], l.vector)

def project_point_on_circle(p, c):
	"""Project point p onto hypersphere c."""
	return c.center + npx.normalize(p - c.center) * c.radius


def point_circle_delta(p, c):
	"""Signed distance from point to circle surface."""
	return npx.distance(p, c.center) - c.radius


def point_circle_distance(p, c):
	"""Distance from point to circle (0 if inside)."""
	return max(point_circle_delta(p, c), 0.)



def point_line_distance(p, l): return np.linalg.norm(project_point_on_line(p, l) - p)

def point_segment_closest_point(p, l):
	t = npx.inverse_lerp(*l, p)
	return npx.lerp(*l, np.clip(t, 0, 1))

def point_segment_distance(p, l): return np.linalg.norm(point_segment_closest_point(p, l) - p)

def circle_line_delta(c, l): return point_line_distance(c.center, l) - c.radius
"""Subtracting the circle’s radius gives the signed distance from the circle’s edge to the line:
	If the result is positive, the line is outside the circle.
	If the result is zero, the line is tangent to the circle.
	If the result is negative, the line intersects the circle."""

def circle_line_distance(c, l): return max(circle_line_delta(c, l), 0.)

def circle_segment_delta(c, l): return point_segment_distance(c.center, l) - c.radius

def circle_segment_distance(c, l): return max(circle_segment_delta(c, l), 0.)

def circle_polyline_distance(c, v):
	return min([circle_segment_distance(c, x) for x in v.edges])

def circle_rect_distance(c, rect):
	return circle_polyline_distance(c, rect2.corners(rect))







def circle_contains_point(c, p):
	"""Return True if point is inside or on circle."""
	return point_circle_delta(p, c) <= 0


def circle_circle_delta(a, b):
	"""Signed distance between circle surfaces."""
	return npx.distance(a.center, b.center) - (a.radius + b.radius)


def circle_circle_distance(a, b):
	"""Distance between circles (0 if overlapping)."""
	return max(circle_circle_delta(a, b), 0.0)


def circle_intersects_circle(a, b):
	"""Return True if circles overlap."""
	return circle_circle_delta(a, b) < 0


def circle_tangents_circle(a, b, tol=1e-12):
	"""Return True if circles are tangent."""
	return abs(circle_circle_delta(a, b)) < tol


def circle_circle_shortest_segment(a, b):
	"""Shortest segment between two circles."""
	p1 = project_point_on_circle(b.center, a)
	p2 = project_point_on_circle(a.center, b)
	return line([p1, p2])

def segments_shape_intersection(segments, other, func):
	"""
	Compute intersections between a list of segments and another object.
	func must be a segment-shape intersection function.
	"""
	result = []
	for s in segments:
		inter = func(other, s)
		if inter is not None:
			result.append(inter)
	return result


def boundary_line_intersection(polygon, line):
	return segments_shape_intersection(polygon.edges, line, line_segment_intersection)


def boundary_ray_intersection(polygon, ray):
	return segments_shape_intersection(polygon.edges, ray, ray_segment_intersection)


def boundary_segment_intersection(polygon, segment):
	return segments_shape_intersection(polygon.edges, segment, segment_segment_intersection)





def segment_contains_segment(a, b):	# check if segment a contains segment b
	return all(point_on_segment(a, x) for x in b)

def arrow_contains_arrow(a, b):	# check if arrow a contains arrow b
	if segment_contains_segment(a, b):
		return np.array_equal(line(a).direction, line(b).direction)
	return False


def boundary_contains_point(p, point): return any(point_on_segment(e, point) for e in p.edges)

def interior_contains_point(p, point): return p.contains_point(point) and not boundary_contains_point(p, point)

def polygon_contains_point(p, point): return p.contains_point(point) or boundary_contains_point(p, point)


def boundary_contains_points(p, points): return all(boundary_contains_point(p, pt) for pt in points)

def interior_contains_points(p, points): return all(interior_contains_point(p, pt) for pt in points)

def polygon_contains_points(p, points): return all(polygon_contains_point(p, pt) for pt in points)


def boundary_contains_segment(p, s): return any(segment_contains_segment(x, s) for x in p.edges)

def interior_contains_segment(p, s):
	if not interior_contains_points(p, s):
		return False
	return not any(segment_segment_intersection(e, s) for e in p.edges)

def polygon_contains_segment(p, s): return boundary_contains_segment(p, s) or interior_contains_segment(p, s)


def pairwise_distances(points: np.ndarray) -> np.ndarray:
	"""
	Compute sorted list of all pairwise distances
	"""
	n = len(points)
	dists = []

	for i in range(n):
		for j in range(i + 1, n):
			d = np.linalg.norm(points[i] - points[j])
			dists.append(d)

	return np.sort(np.array(dists))


def congruent(A: np.ndarray, B: np.ndarray, tol=1e-6) -> bool:
	"""
	Check if two point sets are congruent (isometric)
	"""
	if A.shape != B.shape:
		return False

	dA = pairwise_distances(A)
	dB = pairwise_distances(B)

	return np.allclose(dA, dB, atol=tol)


def similar(A: np.ndarray, B: np.ndarray, tol=1e-6) -> bool:
	"""
	Check if two point sets are similar (up to scaling)
	"""
	if A.shape != B.shape:
		return False

	dA = pairwise_distances(A)
	dB = pairwise_distances(B)

	# Avoid division by zero
	if np.any(dA == 0):
		return False

	ratios = dB / dA

	return np.allclose(ratios, ratios[0], atol=tol)






#ADD SHAPE SVG DRAW METHODS
#import pyx.generic.generic as generic
#shapes = [points, polybezier, circle, ellipse, line, polyline, rect, group, arc, Transform, Mesh]
#shapes = [shape]	#TEST IT LATER
#for x in shapes: generic.make_Element(x)
#	x.set = lambda self, **attrib: generic.set(self, attrib={**getattr(self, "attrib", {}), **attrib})
#	x.get = lambda self, *keys: [self.attrib[k] for k in keys] if hasattr(self, 'attrib') else None



def findall_at_distance(point, others, dist, tol=1e-6, metric=lambda x, y: np.linalg.norm(x - y), mask=None):
	return List(others).find_indices(lambda x: abs(metric(point, x) - dist) < tol, mask=mask)

def findall_in_distance(point, others, dist, tol=1e-6, metric=lambda x, y: np.linalg.norm(x - y), mask=None):
	return List(others).find_indices(lambda x: metric(point, x) <= dist + tol, mask=mask)






def on_circle(n, r=1.0, center=np.zeros(2), start=0.0):	#regular polygon
	return polyline([npx.polar_to_cartesian(r, start + 2.0 * math.pi * (i / n)) + center for i in range(n)])

def on_arc(n, r=1.0, center=np.zeros(2), start=0.0, size=2.0 * math.pi):
	return polyline([npx.polar_to_cartesian(r, start + size * (i / (n - 1))) + center for i in range(n)])

"""def on_sphere(radius=1.0, stacks=16, slices=32, center=np.zeros(3)):
	v = []
	for theta in npx.subdivide(0.0, math.pi, stacks):
		for phi in npx.subdivide(0.0, math.pi * 2.0, slices):
			v.append(npx.spherical_to_cartesian(radius, theta, phi) + center)
	return v"""







def propagate_transform(g):
	for child in g:
		g.xform.append(child.xform)

		if isinstance(child, group):
			propagate_transform(child)

def Transform_to_group(self):
	g = group().set(transform=self)
	g.id = getattr(self, 'id', None)

	shape = getattr(self, 'shape', None)

	if shape is not None:
		if isinstance(shape, group):	#multipath case
			shape.set_children(**self.attrib)
		else:
			shape.set(**self.attrib)
		g.append(shape)
		propagate_transform(g)

	for child in self.children:
		child_group = child.to_group()

		if child_group:
			g.append(child_group)

	return g

Transform.to_group = Transform_to_group





def rect_grid(axes):
	axes = [sorted(x) for x in axes]

	return [
		rect.min_max(
			[a[j] for a, j in zip(axes, indices)],
			[a[j + 1] for a, j in zip(axes, indices)]
		)
		for indices in itertools.product(*[
			range(len(x) - 1) for x in axes
		])
	]

def rect_partition(bounds, points=()):
	axes = [{bounds.min[i], bounds.max[i]} for i in range(bounds.dim)]

	for point in points:
		for i in range(bounds.dim):
			if bounds.min[i] < point[i] < bounds.max[i]:
				axes[i].add(point[i])

	return rect_grid(axes)

def subtract_rects(bounds, holes):
	points = [p for hole in holes for p in (hole.min, hole.max)]

	return [
		rect for rect in rect_partition(bounds, points)
		if not any(
			all(
				hole.min[i] < (rect.min[i] + rect.max[i]) / 2 < hole.max[i]
				for i in range(bounds.dim)
			)
			for hole in holes
		)
	]

def rect_difference(a, b):
	return subtract_rects(a, [b])



def point_in_triangle(triangle, point, eps=1e-9):	#works in any dimension

	a, b, c = triangle

	v0 = c - a
	v1 = b - a
	v2 = point - a

	d00 = v0 @ v0
	d01 = v0 @ v1
	d11 = v1 @ v1
	d02 = v0 @ v2
	d12 = v1 @ v2

	denom = d00*d11 - d01*d01

	if abs(denom) < eps:
		return False

	u = (d11*d02 - d01*d12) / denom
	v = (d00*d12 - d01*d02) / denom

	projection = a + u*v0 + v*v1

	return (
		np.linalg.norm(point - projection) <= eps and
		u >= -eps and
		v >= -eps and
		u + v <= 1 + eps
	)







#BOOLEAN OPERATION

"""def _boolean(a, b, operation="union", epsilon=1e-9):

	if operation not in ("union", "intersection", "difference"):
		raise ValueError("Invalid boolean operation")

	a = a.orient(1)
	b = b.orient(1)

	# Split edges at intersections.
	pa = polyline.clip(a, b)
	pb = polyline.clip(b, a)

	def inside(p):
		x = a.contains_point(p)
		y = b.contains_point(p)

		if operation == "intersection":
			return x and y

		if operation == "union":
			return x or y

		return x and not y

	def key(p):
		return tuple(np.round(p / epsilon).astype(np.int64))

	edges = {}

	def collect(poly):
		for edge in poly.edges:

			p = np.asarray(edge[0], dtype=float)
			q = np.asarray(edge[1], dtype=float)

			d = q - p
			length = np.linalg.norm(d)

			if length < epsilon:
				continue

			mid = (p + q) / 2
			normal = np.array([-d[1], d[0]]) / length

			offset = min(length * 1e-5, epsilon * 100)

			left = inside(mid + normal * offset)
			right = inside(mid - normal * offset)

			if left == right:
				continue

			if not left:
				p, q = q, p

			k = (key(p), key(q))
			reverse = (k[1], k[0])

			if reverse in edges:
				del edges[reverse]
			else:
				edges[k] = (p, q)

	collect(pa)
	collect(pb)

	if not edges:
		return []

	edges = list(edges.values())

	# Build edge connectivity.
	outgoing = {}

	for i, (p, q) in enumerate(edges):
		outgoing.setdefault(key(p), []).append(i)

	used = set()
	contours = []

	for start in range(len(edges)):

		if start in used:
			continue

		contour = []
		index = start

		while index not in used:

			used.add(index)

			p, q = edges[index]
			contour.append(p)

			candidates = [
				i for i in outgoing.get(key(q), [])
				if i not in used
			]

			if not candidates:
				break

			angle = np.arctan2(p[1] - q[1], p[0] - q[0])

			def turn(i):
				x, y = edges[i]
				next_angle = np.arctan2(y[1] - x[1], y[0] - x[0])
				return (angle - next_angle) % (2 * np.pi)

			index = min(candidates, key=turn)

		if key(edges[index][1]) == key(contour[0]) and len(contour) >= 3:
			contours.append(polyline(contour, closed=True))


	for i, polygon in enumerate(contours):	# Depth: 0=exterior(+), 1=hole(-), 2=island(+), 3=hole(-), alternating by nesting.

		depth = sum(
			other.contains_point(polygon[0])
			for j, other in enumerate(contours)
			if i != j
		)

		positive = depth % 2 == 0

		if (polygon.shoelace > 0) != positive:
			polygon.reverse()

	
	return group(contours)"""


def clip(p1, p2, epsilon=1e-9):

	def contours(geometry):
		if isinstance(geometry, polyline):
			return [geometry]

		result = []

		for item in geometry:
			result.extend(contours(item))

		return result

	def clip_polygon(a, b):

		result = []

		for p, q in a.edges:

			d = q - p
			length_sq = np.dot(d, d)

			if length_sq < epsilon:
				continue

			points = [p, q]

			for polygon in b:
				for edge in polygon.edges:

					inter = segment_segment_intersection(line([p, q]), edge)

					if inter is None:
						continue

					inter = np.asarray(inter, dtype=float)

					if inter.ndim == 1:
						inter = [inter]

					for x in inter:
						t = np.dot(x - p, d) / length_sq

						if epsilon < t < 1 - epsilon:
							points.append(x)

			points.sort(key=lambda x: np.dot(x - p, d) / length_sq)

			for x in points:
				if not result or not np.allclose(x, result[-1], atol=epsilon):
					result.append(x)

		if a.closed and len(result) > 1:
			if np.allclose(result[0], result[-1], atol=epsilon):
				result.pop()

		return polyline(result, closed=a.closed)

	a = contours(p1)
	b = contours(p2)

	result = [clip_polygon(p, b) for p in a]

	return result[0] if isinstance(p1, polyline) else group(result)




def _boolean(a, b, operation="union", epsilon=1e-9):		# Depth: 0=exterior(+), 1=hole(-), 2=island(+), 3=hole(-), alternating by nesting. a and b can be polygons or geometries
	#print(a, b)
	if operation not in ("union", "intersection", "difference"):
		raise ValueError("Invalid boolean operation")

	def contours(geometry):
		
		if isinstance(geometry, polyline):
			return [geometry]

		if isinstance(geometry, (list, tuple)):
			return [
				polygon
				for item in geometry
				for polygon in contours(item)
			]

		return []

	a = contours(a)
	b = contours(b)

	def inside(p, geometry):
		return sum(
			1 if polygon.shoelace > 0 else -1
			for polygon in geometry
			if polygon.contains_point(p)
		) > 0

	def result_inside(p):
		x = inside(p, a)
		y = inside(p, b)

		if operation == "union":
			return x or y

		if operation == "intersection":
			return x and y

		return x and not y

	def key(p):
		return tuple(np.round(p / epsilon).astype(np.int64))

	edges = {}

	def collect(source, cutters):
	
		for polygon in source:
	
			clipped = clip(polygon, cutters)
	
			for edge in clipped.edges:
	
				p, q = map(lambda x: np.asarray(x, dtype=float), edge)
	
				d = q - p
				length = np.linalg.norm(d)
	
				if length < epsilon:
					continue
	
				mid = (p + q) / 2
				normal = np.array([-d[1], d[0]]) / length
				offset = min(length * 1e-5, epsilon * 100)
	
				left = result_inside(mid + normal * offset)
				right = result_inside(mid - normal * offset)
	
				if left == right:
					continue
	
				if not left:
					p, q = q, p
	
				k = (key(p), key(q))
				reverse = (k[1], k[0])
	
				if reverse in edges:
					del edges[reverse]
				else:
					edges[k] = (p, q)


	
	collect(a, b)
	collect(b, a)

	if not edges:
		return group([])

	# Build edge connectivity.
	edges = list(edges.values())
	outgoing = {}

	for i, (p, q) in enumerate(edges):
		outgoing.setdefault(key(p), []).append(i)

	used = set()
	result = []

	for start in range(len(edges)):

		if start in used:
			continue

		contour = []
		index = start

		while index not in used:

			used.add(index)

			p, q = edges[index]
			contour.append(p)

			candidates = [
				i for i in outgoing.get(key(q), [])
				if i not in used
			]

			if not candidates:
				break

			angle = np.arctan2(p[1] - q[1], p[0] - q[0])

			def turn(i):
				x, y = edges[i]
				next_angle = np.arctan2(y[1] - x[1], y[0] - x[0])
				return (angle - next_angle) % (2 * np.pi)

			index = min(candidates, key=turn)

		if key(edges[index][1]) == key(contour[0]) and len(contour) >= 3:
			result.append(polyline(contour, closed=True))

	return group(result)






















intersect = partial(_boolean, operation="intersection")
unite = partial(_boolean, operation="union")
subtract = partial(_boolean, operation="difference")

def _boolean_all(polygons, operation, epsilon=1e-9):
	return group(reduce(
		lambda a, b: [
			result
			for contour in a
			for result in _boolean(contour, b, operation, epsilon)
		],
		polygons[1:],
		[polygons[0]]
	) if polygons else [])

intersect_all = partial(_boolean_all, operation="intersection")
unite_all = partial(_boolean_all, operation="union")
subtract_all = partial(_boolean_all, operation="difference")

class boolean(group, shape):
	def __init__(self, *shapes):
		if len(shapes) == 1 and isinstance(shapes[0], (list, tuple)):
			shapes = shapes[0]

		if len(shapes) < 2:
			raise ValueError("At least two shapes are required")

		super().__init__(shapes)

class difference(boolean):
	pass

class intersection(boolean):
	pass

class union(boolean):
	pass



def dissect(exterior, holes=(), epsilon=1e-9):	#Connects holes to the exterior boundary

	def inside_polygon(p):
		return (exterior.contains_point(p) and not any(h.contains_point(p) for h in holes))

	def visible(a, b, rings, boundary):

		for ring in rings + [boundary]:

			for x in ring.edges:
				intersection = segment_segment_intersection(line([a, b]), x)

				if intersection is None:
					continue

				# Allow contact only at bridge endpoints
				if np.asarray(intersection).shape == a.shape:
					if np.allclose(intersection, a) or np.allclose(intersection, b):
						continue

				return False

		return inside_polygon((a + b) / 2)

	def bridge(boundary, hole, rings):

		# Rightmost hole vertex
		hi = np.argmax(hole[:, 0])
		h = hole[hi]

		# Find the closest visible boundary vertex
		candidates = []

		for i, p in enumerate(boundary):
			if visible(h, p, rings, boundary):
				candidates.append((np.linalg.norm(p - h), i))

		if not candidates:
			raise ValueError("Could not find a visible bridge for hole")

		_, oi = min(candidates)

		# Walk around the hole and duplicate bridge endpoints
		loop = np.concatenate((hole[hi:], hole[:hi + 1]))

		return np.concatenate((boundary[:oi + 1], loop, boundary[oi:oi + 1], boundary[oi + 1:]))

	exterior = exterior.orient(1)	# Exterior must be counterclockwise

	holes = [x.orient(-1) for x in holes]	# Holes must be clockwise

	polygon = exterior

	for hole in sorted(holes, key=lambda h: -np.max(h[:, 0])):
		remaining = [x for x in holes if x is not hole]
		polygon = bridge(polyline(polygon, closed=True), hole, remaining)

	return polyline(polygon, closed=True)


