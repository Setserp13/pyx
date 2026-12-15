
import os
import winreg
import struct

from pathlib import Path
from dataclasses import dataclass, replace


# ============================================================
# Font
# ============================================================

@dataclass
class Font:
	path: str
	title: str
	family: str
	style: str
	weight: int
	italic: bool
	format: str
	postscript_name: str = ""
	face_index: int = 0

	@classmethod
	def load(cls, path, face_index=0):
		fonts = cls.load_all(path)

		if not 0 <= face_index < len(fonts):
			raise IndexError("Invalid font face index")

		return fonts[face_index]

	@classmethod
	def load_all(cls, path):
		return _read_font(path)

	def variation(
		self,
		weight=None,
		italic=None,
		embolden=0.0,
		spacing=0.0,
		features=None
	):
		return FontVariant(
			font=self,
			weight=self.weight if weight is None else weight,
			italic=self.italic if italic is None else italic,
			embolden=embolden,
			spacing=spacing,
			features=features or {}
		)


@dataclass
class FontVariant:
	font: Font
	weight: int
	italic: bool
	embolden: float = 0.0
	spacing: float = 0.0
	features: dict = None


# ============================================================
# Font metadata reader
# ============================================================

def _read_font(path):
	path = Path(path)
	result = []

	try:
		data = path.read_bytes()

		if data[:4] == b"ttcf":
			count = struct.unpack_from(">I", data, 8)[0]
			offsets = struct.unpack_from(f">{count}I", data, 12)
		else:
			offsets = (0,)

		for face_index, font_offset in enumerate(offsets):
			num_tables = struct.unpack_from(
				">H", data, font_offset + 4
			)[0]

			tables = {}

			for i in range(num_tables):
				pos = font_offset + 12 + i * 16

				tag, checksum, offset, length = struct.unpack_from(
					">4sIII", data, pos
				)

				tables[tag.decode("ascii")] = (offset, length)

			if "name" not in tables:
				continue

			name_offset, name_length = tables["name"]
			name_data = data[name_offset:name_offset + name_length]

			_, count, string_offset = struct.unpack_from(
				">HHH", name_data, 0
			)

			names = {}

			for i in range(count):
				record = struct.unpack_from(
					">6H", name_data, 6 + i * 12
				)

				platform, encoding, language, name_id, length, offset = record

				raw = name_data[
					string_offset + offset:
					string_offset + offset + length
				]

				try:
					value = raw.decode(
						"utf-16-be" if platform in (0, 3) else "mac_roman"
					).strip("\x00")

					if value:
						score = (
							platform == 3,
							language == 0x0409
						)

						old = names.get(name_id)

						if old is None or score > old[0]:
							names[name_id] = (score, value)

				except UnicodeDecodeError:
					continue

			names = {
				key: value[1]
				for key, value in names.items()
			}

			weight = 400

			if "OS/2" in tables:
				offset, length = tables["OS/2"]

				if length >= 6:
					weight = struct.unpack_from(">H", data, offset + 4)[0]

			italic = False

			if "head" in tables:
				offset, length = tables["head"]

				if length >= 46:
					flags = struct.unpack_from(">H", data, offset + 44)[0]
					italic = bool(flags & 2)

			result.append(Font(
				path=str(path.resolve()),
				title=names.get(4, path.stem),
				family=names.get(16) or names.get(1, ""),
				style=names.get(17) or names.get(2, "Regular"),
				weight=weight,
				italic=italic,
				format=path.suffix[1:].upper(),
				postscript_name=names.get(6, ""),
				face_index=face_index
			))

	except (OSError, struct.error, UnicodeError):
		pass

	return result


# ============================================================
# FontManager
# ============================================================

class FontManager:

	_fonts = None

	@classmethod
	def load(cls):
		if cls._fonts is not None:
			return cls._fonts

		fonts = []
		seen = set()

		locations = [
			(
				winreg.HKEY_LOCAL_MACHINE,
				r"SOFTWARE\Microsoft\Windows NT\CurrentVersion\Fonts",
				Path(os.environ["WINDIR"]) / "Fonts"
			),
			(
				winreg.HKEY_CURRENT_USER,
				r"SOFTWARE\Microsoft\Windows NT\CurrentVersion\Fonts",
				Path(os.environ["LOCALAPPDATA"])
				/ "Microsoft" / "Windows" / "Fonts"
			)
		]

		for hive, key_path, directory in locations:
			try:
				with winreg.OpenKey(hive, key_path) as key:
					count = winreg.QueryInfoKey(key)[1]

					for i in range(count):
						title, filename, _ = winreg.EnumValue(key, i)

						if not isinstance(filename, str):
							continue

						path = Path(filename)

						if not path.is_absolute():
							path = directory / path

						if not path.is_file():
							continue

						if path.suffix.lower() not in (
							".ttf", ".otf", ".ttc"
						):
							continue

						key_id = str(path.resolve()).casefold()

						if key_id in seen:
							continue

						seen.add(key_id)
						fonts.extend(_read_font(path))

			except OSError:
				continue

		cls._fonts = fonts
		return fonts

	@classmethod
	def all(cls):
		return list(cls.load())

	@classmethod
	def get(cls, title):
		title = title.casefold()

		return next(
			(f for f in cls.load() if f.title.casefold() == title),
			None
		)

	@classmethod
	def find(cls, query):
		query = query.casefold()

		return [
			f for f in cls.load()
			if query in f.title.casefold()
			or query in f.family.casefold()
			or query in f.style.casefold()
		]

	@classmethod
	def family(cls, name):
		name = name.casefold()

		return [
			f for f in cls.load()
			if f.family.casefold() == name
		]

	@classmethod
	def families(cls):
		return sorted({
			f.family for f in cls.load() if f.family
		})

	@classmethod
	def refresh(cls):
		cls._fonts = None
		return cls.load()

	@classmethod
	def add(cls, path):
		fonts = _read_font(path)

		if cls._fonts is None:
			cls.load()

		known = {
			(f.path.casefold(), f.face_index)
			for f in cls._fonts
		}

		for font in fonts:
			key = (font.path.casefold(), font.face_index)

			if key not in known:
				cls._fonts.append(font)
				known.add(key)

		return fonts



if __name__ == "__main__":
	
	arial = FontManager.get("Arial")

	fonts = FontManager.find("Roboto")

	arial_family = FontManager.family("Arial")

	all_families = FontManager.families()
