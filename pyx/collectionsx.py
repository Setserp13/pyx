import copy
import random
import numpy as np
#from pyx.array_utility import find_index

def escape(value, sep=','):
	value = str(value)
	if any(c in value for c in (sep, '"', '\n', '\r')):
		return '"' + value.replace('"', '""') + '"'
	return value


def dsv(arr, sep=',', end='\n', fmt=None):
	if fmt is None:
		fmt = lambda v: escape(v, sep)

	return end.join(sep.join(fmt(v) for v in row) for row in arr)

class distinct_list(list):
	def append(self, item):
		if item not in self:
			super().append(item)

def equivalence(arr, equals):	#classes de equivalência
	result = []
	used = [False]*len(arr)

	for i in range(len(arr)):
		if used[i]:
			continue

		group = [i]
		used[i] = True

		for j in range(i+1, len(arr)):
			if not used[j] and equals(arr[i], arr[j]):
				group.append(j)
				used[j] = True

		result.append(group)

	return result

def split_before(arr, match):
	result, current = [], []

	for x in arr:
		if match(x) and current:
			result.append(current)
			current = []

		current.append(x)

	if current:
		result.append(current)

	return result

def get_item(array, indices, dflt=None):	#works for any-dimensional jagged array
	cur = array
	for idx in indices:
		if not hasattr(cur, "__getitem__"):	# not list-like or not indexable anymore
			return dflt
		if idx < 0 or idx >= len(cur):	# out of range
			return dflt
		cur = cur[idx]
	return cur

def pad(array, pad_width, fill): return array + [fill] * (pad_width - len(array))

def to_str(x):	#Works for: lists, dicts and nested combinations (dicts inside lists, lists inside dicts, etc.)
	if isinstance(x, dict):
		return {str(k): to_str(v) for k, v in x.items()}
	elif isinstance(x, list):
		return [to_str(v) for v in x]
	else:
		return str(x)


def call(func, *args):
	return func(*args[:func.__code__.co_argcount])


class Dict:
	def items(dct, keys): return { x: dct[x] for x in keys if x in dct } #also works with list and tuple
	def get(dct, key, dflt_value=None): return dct[key] if key in dct else dflt_value

class List(list):
	
	def get(self, index, default=None):
		try:
			return self[index]
		except IndexError:
			return default

	def get_all(self, indices, default=None):
		return [self.get(i, default) for i in indices]

	def find_index(self, predicate):
		return next((i for i, v in enumerate(self) if predicate(v)), -1)

	def find_last_index(self, predicate):
		return next((i for i in range(len(self)-1, -1, -1) if predicate(self[i])), -1)

	def find_indices(self, predicate):
		return [i for i, v in enumerate(self) if predicate(v)]

	def find(self, predicate, default=None):
		return self.get(self.find_index(predicate), default)

	def find_last(self, predicate, default=None):
		return self.get(self.find_last_index(predicate), default)

	def find_all(self, predicate):
		return self[self.find_indices(predicate)]

	def index_of(self, value):
		return next((i for i, v in enumerate(self) if v == value), -1)
	
	def last_index_of(self, value):
		return next((i for i in range(len(self)-1, -1, -1) if self[i] == value), -1)
	
	def indices_of(self, value):
		return [i for i, v in enumerate(self) if v == value]
	
	def exists(self, value):
		return value in self

	def swap(self, i, j):
		temp = self[i]
		self[i] = self[j]
		self[j] = temp
		return self

	def map(array, func):
		return [call(func, x, i) for i, x in enumerate(array)]
	
	def foreach(array, func):
		for i, x in enumerate(array):
			call(func, x, i)
	
	"""@staticmethod
	def items(arr, indices):
		if isinstance(arr, dict):
			return [arr[x] for x in indices if x in arr]
		return [arr[x] for x in indices if isinstance(x, int) and -len(arr) <= x < len(arr)] #also works with dict
	def get(arr, index, dflt_value=None): return arr[index] if index in range(len(arr)) else dflt_value"""

	#Return a k-cycle
	#def arange(ls, k, start=0): return [ls[(start + i) % len(ls)] for i in range(k)]
	#def arange(ls, k, start=0, cycle=True): return [ls[(start + i) % len(ls)] for i in range(k if cycle else min(k, len(ls) - start))]
	def arange(ls, k, start=0, cycle=True):
		if cycle:
			n = len(ls)
			return [ls[(start + i) % n] for i in range(k)]
		else:
			return ls[max(start, 0):min(start + k, len(ls))]
	
	def aranges(ls, k, start=0, cycle=True): return [List.arange(ls, k, start + i) for i in range(len(ls) - (0 if cycle else (k - 1)))]

	def batch(lst, size):
		for i in range(0, len(lst), size):
			yield lst[i:i+size]

def get_random(ls, amount):	#amount can be an int in [0, len(ls) - 1] or a float in [0.0, 1.0]
	count = int(len(ls) * amount) if isinstance(amount, float) else amount
	result = copy.copy(ls)
	for i in range(len(ls) - count):
		result.pop(random.randint(0, len(result)-1))
	return result

def lshift(arr, n=1): return arr[n:] + arr[:n]		#Left shift the array arr by n positions

def rshift(arr, n=1): return arr[-n:] + arr[:-n]	#Right shift the array arr by n positions

class bag(List):	#each item in bag is a tuple like (item, count)
	def to_list(self):
		result = []
		for x in self:
			result += [x[0]] * x[1]
		return result

	def to_set(self): #return the underlying set
		return [x[0] for x in self]

	def append(self, item, count=1):
		index = self.find_index(lambda x: x[0] == item)
		if index > -1:
			self[index][1] += count
		else:
			super().append([item, count])

	def from_list(ls):
		result = bag()
		for x in ls:
			result.append(x)
		return result

from itertools import product

from collections.abc import Iterable


CONTAINER_TYPES = (list, tuple, np.ndarray)


def walk(items, depth=None, include_self=True, types=CONTAINER_TYPES):
	if include_self:
		yield items

	if depth is not None and depth < 1:
		return

	for item in items:
		if isinstance(item, types):
			yield from walk(
				item,
				depth - 1 if depth is not None else None,
				include_self,
				types
			)
		else:
			yield item


def deepiter(items, depth=None, types=CONTAINER_TYPES):
	yield from walk(items, depth, False, types)


def flatten(items, times=None, types=CONTAINER_TYPES):
	return list(deepiter(items, times, types))

def find(items, predicate, include_self=False, types=CONTAINER_TYPES):
	return next(
		(
			item for item in walk(
				items, include_self=include_self, types=types
			)
			if predicate(item)
		),
		None
	)

def findall(items, predicate, include_self=False, types=CONTAINER_TYPES):
	return [
		item for item in walk(
			items, include_self=include_self, types=types
		)
		if predicate(item)
	]







"""class graph(List):	#list):
	def __init__(self, *args):
		super().__init__(args)
		self.adjacency = [[] for _ in range(len(args))]

	def append(self, item):
		super().append(item)
		self.adjacency.append([])

	def extend(self, items):
		for x in items:
			self.append(x)

	def insert(self, index, item):
		super().insert(index, item)
		self.adjacency.insert(index, [])
		for adj in self.adjacency:	#Shift up indices greater than inserted
			adj[:] = [j if j < index else j + 1 for j in adj]

	def remove_at(self, index):
		super().pop(index)
		self.adjacency.pop(index)
		for adj in self.adjacency:	#Clean all references to this index, shift down indices greater than removed
			adj[:] = [j if j < index else j - 1 for j in adj if j != index]

	def remove(self, item):
		if item in self:
			index = self.index(item)
			self.remove_at(index)

	def add_arrow(self, i, j): self.adjacency[i].append(j)

	def add_edge(self, i, j):
		self.add_arrow(i, j)
		self.add_arrow(j, i)

	def add_arrows(self, args):
		for x in args: self.add_arrow(*x)

	def add_edges(self, args):
		for x in args: self.add_edge(*x)

	def neighbors_at(self, i): return self.get_all(self.adjacency[i])	#List.items(self, self.adjacency[i])

	def neighbors(self, item):
		if item in self:
			return self.neighbors_at(self.index_of(item))	#self.index(item))

	def spanning_tree(self, start=0):
		n = len(self.adjacency)
		visited = [False]*n
		tree_edges = []
		def dfs(u):
			visited[u] = True
			for v in self.adjacency[u]:
				if not visited[v]:
					tree_edges.append((u, v))
					dfs(v)
		dfs(start)
		#return tree_edges
		result = graph(*self)
		result.add_edges(tree_edges)
		return result

	def arrows_from(self, i): return [(i, j) for j in self.adjacency[i]]
	#def edges_at(self, i): return [{i, j} for j in self.adjacency[i]]
	def arrows(self): return flatten([self.arrows_from(i) for i in range(len(self))])
	def edges(self): return list({tuple(sorted(e)) for e in self.arrows()})
	def get_edges(self): return [[self[i], self[j]] for i, j in self.edges()]"""

class graph(List):
	def __init__(self, *args):
		super().__init__(args)
		self.adjacency = [[] for _ in args]

	# --- Vertex management ---

	def append(self, item):
		super().append(item)
		self.adjacency.append([])

	def extend(self, items):
		for x in items:
			self.append(x)

	def insert(self, index, item):
		index = max(0, min(index, len(self)))

		super().insert(index, item)
		self.adjacency.insert(index, [])

		for adj in self.adjacency:
			adj[:] = [j if j < index else j + 1 for j in adj]

	def remove_at(self, index):
		index %= len(self)

		item = super().pop(index)
		self.adjacency.pop(index)

		for adj in self.adjacency:
			adj[:] = [j - 1 if j > index else j for j in adj if j != index]

		return item

	def pop(self, index=-1):
		return self.remove_at(index)

	def remove(self, item):
		index = list.index(self, item)
		return self.remove_at(index)

	def clear(self):
		super().clear()
		self.adjacency.clear()

	# --- Connections ---

	def add_arrow(self, i, j):
		if j not in self.adjacency[i]:
			self.adjacency[i].append(j)

	def add_edge(self, i, j):
		self.add_arrow(i, j)
		self.add_arrow(j, i)

	def add_arrows(self, args):
		for x in args:
			self.add_arrow(*x)

	def add_edges(self, args):
		for x in args:
			self.add_edge(*x)

	# --- Neighbors ---

	def neighbors_at(self, i):
		return List(self[j] for j in self.adjacency[i])

	def neighbors(self, item):
		if item in self:
			return self.neighbors_at(list.index(self, item))
		return List()

	# --- Traversal ---

	def spanning_tree(self, start=0):
		n = len(self)
		visited = [False] * n
		tree = graph(*self)

		def dfs(u):
			visited[u] = True

			for v in self.adjacency[u]:
				if not visited[v]:
					tree.add_arrow(u, v)
					dfs(v)

		dfs(start)
		return tree

	# --- Edge information ---

	def arrows_from(self, i):
		return [(i, j) for j in self.adjacency[i]]

	def arrows(self):
		return [
			(i, j)
			for i, adj in enumerate(self.adjacency)
			for j in adj
		]

	def edges(self):
		return list({
			(min(i, j), max(i, j))
			for i, j in self.arrows()
		})

	def get_edges(self):
		return [[self[i], self[j]] for i, j in self.edges()]











def list_equal(a, b, equal=np.array_equal):
	return all(equal(a[i], b[i]) for i in range(len(a))) if len(a) == len(b) else False

def contains(a, b, equal=np.array_equal): return all(any(equal(x, y) for y in a) for x in b)

def set_equal(a, b, equal=np.array_equal):
	return contains(a, b, equal=equal) and contains(b, a, equal=equal)

def distinct(ls, equal=np.array_equal):
	result = []
	for x in ls:
		#print(x)
		if not any(equal(x, y) for y in result):
			result.append(x)
	return result

def merge_where(ls, condition, merge_func):
	for i in range(len(ls) - 1, 0, -1):
		for j in range(i - 1, -1, -1):
			if condition(ls[i], ls[j]):
				ls[j] = merge_func(ls[i], ls[j])
				del ls[i]	#ls.pop(i)
				break
	return ls

"""
List (a.k.a. Sequence) → Order matters, Duplicates matter.
Bag (a.k.a. Multiset) → Order does not matter, Duplicates matter.
Set → Order does not matter, Duplicates do not matter.
"""

def ifor(arr, func, index=None):	#indexed for.	iwalk
	if index is None:
		index = []

	if not isinstance(arr, (list, np.ndarray)):	#, tuple)):
		return func(arr, *index)

	for i, item in enumerate(arr):
		ifor(item, func, index + [i])

def imap(arr, func, index=None):	#indexed map.	Apply a function to each element of a jagged array (list), and its index
	if index is None:
		index = []

	if not isinstance(arr, (list, np.ndarray)):	#, tuple)):
		return func(arr, *index)

	return [
		imap(item, func, index + [i])
		for i, item in enumerate(arr)
	]

