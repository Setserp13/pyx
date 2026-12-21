import pyx.numpyx as npx
import pyx.numpyx_geo as geo
from multipledispatch import dispatch
from numbers import Number
import numpy as np
import random
import math
#from pyx.array_utility import index_of
from functools import reduce

def hyperop(a, n, b): #a[n]b = a[n-1](a[n](b-1)), n>=1 #Hyperoperation
    if n == 0: # Successor
        return b + 1
    elif n == 1: # Addition
        return a + b
    elif n == 2: # Multiplication
        return a * b
    elif n == 3: # Exponentiation
        return a ** b
    elif n > 3: # Tetration and beyond
        if b == 0:
            return 1  # Base case for n > 3
        return hyperop(a, n - 1, hyperop(a, n, b - 1))

def fitf(arr, total):
	scale = total / sum(arr)
	return [x * scale for x in arr]

def fiti(arr, total, distribute_remainder=False):
	result = [math.floor(x) for x in fitf(arr, total)]
	remainder = total - sum(result)
	if distribute_remainder:
		for i in range(remainder):
			result[i] += 1
	else:
		result[0] += remainder
	return result

def arg(function, iterables, return_type=tuple):
	#print(iterables)
	return return_type(map(function, *iterables))

def normalize(values): return np.array(values) / max(values)

def normalize2(values): return [npx.inverse_lerp(min(values), max(values), x) for x in values]

def weights(values): return np.array(values) / sum(values)

def sgn(value): return -1 if value < 0 else 1 if value > 0 else 0

def lcm(a, b): return abs(a*b) // math.gcd(int(a), int(b))

@dispatch(Number, Number)	#snap
def floor(value, step): return math.floor(value / step) * step #returns the greatest multiple of step less than or equal to value

@dispatch(Number, Number)
def ceil(value, step): return math.ceil(value / step) * step #returns the smallest multiple of step greater than or equal to value


def min_exp(n, base):
	#return 0 if n <= 1 else math.ceil(math.log(n, base))
	if n <= 1:
		return 0
	if base <= 1:
		raise ValueError("base must be greater than 1")

	exp = 0
	p = 1

	while p < n:
		p *= base
		exp += 1

	return exp

def max_exp(n, base):
	#return 0 if n <= 1 else math.floor(math.log(n, base))
	if n <= 0:
		raise ValueError("n must be positive")
	if base <= 1:
		raise ValueError("base must be greater than 1")

	exp = 0
	p = 1

	while p * base <= n:
		p *= base
		exp += 1

	return exp

def smallest_power(n, base):
	return base ** min_exp(n, base)

def largest_power(n, base):	#largest power of the base b that is less than or equal to n
	return base ** max_exp(n, base)



def next_power(n, m):
	if n < 0 and m % 2 == 0:
		raise ValueError("No real even root for negative n")

	k = math.ceil(abs(n) ** (1 / m))

	return k ** m

def mean(iterable): return sum(iterable) / len(iterable)



def rangef(start, stop, step):
	return [start + step * i for i in range(math.ceil((stop - start) / step))]

def slope(line):
	delta = line[1] - line[0]
	return delta[1] / delta[0] if delta[0] != 0 else float('inf')  # Avoid division by zero



def segment_polygon_intersection(seg, polygon):
	p1, p2 = np.array(seg[0], float), np.array(seg[1], float)
	segment_dir = p2 - p1
	points = []

	# Go through all polygon edges
	for i in range(len(polygon)):
		a = np.array(polygon[i], float)
		b = np.array(polygon[(i + 1) % len(polygon)], float)

		# Edge direction
		edge = b - a
		den = segment_dir[0] * edge[1] - segment_dir[1] * edge[0]
		if abs(den) < 1e-9:
			continue  # parallel → no intersection

		diff = a - p1
		t = (diff[0] * edge[1] - diff[1] * edge[0]) / den
		u = (diff[0] * segment_dir[1] - diff[1] * segment_dir[0]) / den

		if 0 <= t <= 1 and 0 <= u <= 1:
			# Intersection point
			points.append(p1 + t * segment_dir)

	if geo.polyline.contains_point(polygon, p1):
		points.append(p1)
	if geo.polyline.contains_point(polygon, p2):
		points.append(p2)

	if len(points) < 2:
		return None

	# Sort points along the segment direction
	points = sorted(points, key=lambda p: np.dot(p - p1, segment_dir))
	return [points[0], points[-1]]

def segment_rect_intersection(seg, rect): return segment_polygon_intersection(seg, npx.rect2.corners(rect))


def project_circle_on_line(center, radius, a, b):
	dir = npx.normalize(b - a)
	proj_center = project_point_on_line(center, a, b)
	return geo.line([proj_center - dir * radius, proj_center + dir * radius])







def batch(total, size): return [min(total - (i * size), size) for i in range(math.ceil(total / size))]


#{0 1 2}
#0 1 2 10 11 12 20 21 22 100 ... #Base-3 Numeral System
#0 1 2 00 01 02 10 11 12 20 21 22 000 ... #Alphabetic Enumeration (Spreadsheet-like)

def to_number(s, alphabet='ABCDEFGHIJKLMNOPQRSTUVWXYZ'):
	try:
		return sum(index_of(alphabet, x) * (26 ** i) for i, x in enumerate(reversed(s)))
	except:
		print(f'ValueError: invalid literal: {s}')
