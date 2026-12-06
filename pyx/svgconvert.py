from copy import deepcopy
from io import BytesIO
import cairosvg
from lxml import etree
import pyx.svgx as svgx

#Convert from vector image to raster image

def svg_to_png(root, output_png, rect=None, dpi=96, scale=1):
	tree = root.getroottree()
	if rect is None:
		rect = svgx.page_rect(root)
	else:
		if rect.size[0] < 1 or rect.size[1] < 1: return #'CUZ NO SIZE CAN BE LESSER THAN 1
		svgx.set_viewbox(root, rect)

	# Convert
	tree = root.getroottree()
	#tree = etree.ElementTree(root)
	svg_buffer = BytesIO()	# Create an in-memory file-like object
	tree.write(svg_buffer, encoding='utf-8', xml_declaration=True)
	svg_buffer.seek(0)	# Use the in-memory SVG content directly, no need for a temporary file
	cairosvg.svg2png(file_obj=svg_buffer, write_to=output_png, output_width=rect.size[0] * scale, output_height=rect.size[1] * scale, dpi=dpi, scale=scale)

def element_to_png(element, output_png, rect=None, dpi=96, scale=1):
	if rect is None:
		rect = svgx.from_svg(element).aabb
	if not rect:
		return

	root = svgx.svg(100, 100)	# Build a new SVG
	root.append(element)

	svg_to_png(root, output_png, rect, dpi, scale)
