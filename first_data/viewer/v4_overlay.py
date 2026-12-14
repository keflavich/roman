"""Overlay the Roman program 1054 band-merged catalog (v4) on the bulge color mosaic.

    from v4_overlay import show_mosaic_with_v4
    view = show_mosaic_with_v4(target="266.41684 -29.00781", fov=0.3)

The catalog is a HiPS catalog (progressive catalog) made by gccat_hipscat.py from
roman1054_gc_jwstgc_bandmerged_v4.parquet: the 2.3 M clean astrometric stars
(~confused & pos_from_astro_bands & n_astro >= 3) over the JWST-GC footprint (0.54 deg2 around Sgr A*).
Zoomed out, only the brightest stars are drawn; more appear as you zoom in, and below a FoV of about 1'
every selected star is drawn. Click a star for its catalog values (id, ra, dec, F213/F184/F158/F129 mag,
position errors, n_astro, nearest-neighbour distance).

The catalog is served by a second small web server in this kernel (the same code as the mosaic tiles,
reading a local directory), through the jupyter-server-proxy, so like the mosaic it is only visible in
your own Nexus session. rgb_mosaic_nexus.py is not modified: this module subclasses its widget with a
catalog layer added to the JavaScript.
"""
import os

import ipywidgets
import requests
import traitlets
from IPython.display import display

import rgb_mosaic_nexus as rgb

V4_HIPS = os.path.expanduser("~/gc1054/gccat/hips_v4")
SGRA = "266.41684 -29.00781"

_ANCHOR_ON = "  addLayers();\n  drawFootprints();\n"
_ANCHOR_OFF = '    model.off("change:show_spring_footprints", showFootprints);\n'
_CATALOG_JS = r"""
  // Catalog overlays: one progressive (HiPS) catalog layer per entry of the "catalogs" trait
  // (name, url, color, size, shape, visible). Assign a new list from Python to change them.
  const catalogLayers = {};
  const drawCatalogs = () => {
    model.get("catalogs").forEach((c) => {
      let layer = catalogLayers[c.name];
      if (!layer) {
        layer = A.catalogHiPS(new URL(c.url, document.baseURI).href, {
          name: c.name, color: c.color, sourceSize: c.size, shape: c.shape, onClick: "showPopup",
        });
        aladin.addCatalog(layer);
        catalogLayers[c.name] = layer;
      } else {
        layer.updateShape({ color: c.color, sourceSize: c.size, shape: c.shape });
        layer.reportChange();
      }
      c.visible ? layer.show() : layer.hide();
    });
  };
  drawCatalogs();
  model.on("change:catalogs", drawCatalogs);
"""
for _a in (_ANCHOR_ON, _ANCHOR_OFF):
    if rgb.ESM.count(_a) != 1:
        raise RuntimeError("rgb_mosaic_nexus.ESM has changed; v4_overlay.py needs updating")
ESM_CAT = (rgb.ESM.replace(_ANCHOR_ON, _ANCHOR_ON + _CATALOG_JS)
           .replace(_ANCHOR_OFF, _ANCHOR_OFF + '    model.off("change:catalogs", drawCatalogs);\n'))


class RGBAladinCat(rgb.RGBAladin):
    """The mosaic viewer plus catalog layers."""
    _esm = ESM_CAT
    catalogs = traitlets.List().tag(sync=True)

    def set_catalog(self, name, **changes):
        """Change one catalog layer, e.g. view.set_catalog("Roman 1054 v4", color="red", size=4, visible=False)."""
        self.catalogs = [dict(c, **changes) if c["name"] == name else dict(c) for c in self.catalogs]


def catalog_controls(view):
    """Show/hide, color and marker size for each catalog layer."""
    rows = []
    for c in view.catalogs:
        show = ipywidgets.Checkbox(value=c["visible"], description=c["name"], indent=False, layout={"width": "200px"})
        color = ipywidgets.ColorPicker(value=c["color"], concise=True, layout={"width": "40px"})
        size = ipywidgets.IntSlider(value=c["size"], min=2, max=20, description="size", layout={"width": "260px"})
        shape = ipywidgets.Dropdown(options=["circle", "square", "plus", "cross", "rhomb", "triangle"],
                                    value=c["shape"], layout={"width": "110px"})

        def update(_, name=c["name"], show=show, color=color, size=size, shape=shape):
            view.set_catalog(name, visible=show.value, color=color.value, size=size.value, shape=shape.value)

        for w in (show, color, size, shape):
            w.observe(update, names="value")
        rows.append(ipywidgets.HBox([show, color, size, shape]))
    return ipywidgets.VBox(rows)


def show_mosaic_with_v4(hips_cat=V4_HIPS, name="Roman 1054 v4", color="#00ff66", size=7, shape="circle",
                        visible=True, notebook_base=None, **mosaic_kwargs):
    """show_mosaic(**mosaic_kwargs) with the v4 catalog as a layer on top; returns the view.

    hips_cat   directory of the HiPS catalog (made by gccat_hipscat.py)
    name, color, size, shape, visible   the layer's look; change later with the controls or view.set_catalog
    mosaic_kwargs   anything show_mosaic takes: balance, target, fov, cuts, show_footprints, ...
    """
    if not os.path.isfile(os.path.join(hips_cat, "properties")):
        raise FileNotFoundError(f"No HiPS catalog in {hips_cat}: run python -I ~/gc1054/gccat_hipscat.py v4")
    port = rgb.tile_server_port(hips_cat)
    status = requests.get(f"http://127.0.0.1:{port}/properties", timeout=10).status_code
    print(f"Catalog server on port {port}: properties {status}")
    base = notebook_base or os.environ.get("JUPYTERHUB_SERVICE_PREFIX")
    if not base:
        raise RuntimeError("JUPYTERHUB_SERVICE_PREFIX is not set; pass notebook_base, e.g. /user/<name>/")
    url = f"{base.rstrip('/')}/proxy/{port}"

    mosaic_kwargs.setdefault("target", SGRA)
    mosaic_kwargs.setdefault("fov", 0.3)
    widget_class, rgb.RGBAladin = rgb.RGBAladin, RGBAladinCat   # show_mosaic builds the subclass
    try:
        view = rgb.show_mosaic(notebook_base=notebook_base, **mosaic_kwargs)
    finally:
        rgb.RGBAladin = widget_class
    view.catalogs = [{"name": name, "url": url, "color": color, "size": size, "shape": shape, "visible": visible}]
    display(catalog_controls(view))
    return view
