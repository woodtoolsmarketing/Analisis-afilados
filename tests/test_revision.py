"""Pruebas de la pantalla de revision (la del microscopio).

No abren ninguna ventana: `componer` devuelve la imagen y el mapa de botones, y todo lo que
importa se puede comprobar sobre eso. Lo que se prueba es lo que romperia la pantalla en el
taller sin que nadie lo note al mirarla de reojo: botones que se pisan entre si, botones que
se salen del lienzo, y el clic que cae en el boton equivocado.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from afilado import revision, tipografia
from afilado.config import AppConfig
from afilado.memoria import Juicio, Vecino
from afilado.tipos import Veredicto

_RAIZ = Path(__file__).resolve().parents[1]


@pytest.fixture
def cfg() -> AppConfig:
    return AppConfig(clases=["aprobada", "rechazada"], clases_defecto=["rechazada"])


def _imagen(ancho: int = 800, alto: int = 600) -> np.ndarray:
    return np.full((alto, ancho, 3), 120, np.uint8)


def _rects_se_solapan(a, b) -> bool:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    return ax1 < bx2 and bx1 < ax2 and ay1 < by2 and by1 < ay2


@pytest.mark.parametrize("congelado", [False, True])
def test_los_botones_no_se_pisan_entre_si(cfg: AppConfig, congelado: bool) -> None:
    """Dos botones superpuestos significan que un clic puede guardar la clase equivocada."""
    estado = revision.EstadoRevision(congelado=congelado, capturas=12)

    pantalla = revision.componer(_imagen(), _imagen(), cfg, estado)

    rects = list(pantalla.botones.values())
    for i, primero in enumerate(rects):
        for segundo in rects[i + 1 :]:
            assert not _rects_se_solapan(primero, segundo), pantalla.botones


@pytest.mark.parametrize("congelado", [False, True])
def test_los_botones_entran_en_el_lienzo(cfg: AppConfig, congelado: bool) -> None:
    """Un boton dibujado fuera del lienzo no se ve, pero igual acepta clics: peor todavia."""
    estado = revision.EstadoRevision(congelado=congelado, capturas=3)

    pantalla = revision.componer(_imagen(), _imagen(), cfg, estado)
    alto, ancho = pantalla.imagen.shape[:2]

    for nombre, (x1, y1, x2, y2) in pantalla.botones.items():
        assert 0 <= x1 < x2 <= ancho, f"{nombre} se sale a lo ancho"
        assert 0 <= y1 < y2 <= alto, f"{nombre} se sale a lo alto"


def test_el_clic_cae_en_el_boton_que_se_ve(cfg: AppConfig) -> None:
    estado = revision.EstadoRevision(congelado=True)

    pantalla = revision.componer(_imagen(), _imagen(), cfg, estado)

    for nombre, (x1, y1, x2, y2) in pantalla.botones.items():
        centro = ((x1 + x2) // 2, (y1 + y2) // 2)
        assert pantalla.boton_en(*centro) == nombre
    assert pantalla.boton_en(0, 0) is None


def test_en_vivo_solo_se_puede_revisar_o_salir(cfg: AppConfig) -> None:
    """Antes de congelar no hay nada que guardar: ofrecerlo invitaria a archivar una foto
    movida, que es basura para el dataset."""
    pantalla = revision.componer(_imagen(), _imagen(), cfg, revision.EstadoRevision())

    # La pantalla clasica no lleva el boton de CONCEPTOS: el panel se abre igual con la
    # tecla 'c'. La del taller es la simple, y ahi si esta el boton.
    assert set(pantalla.botones) == {"revisar", "salir"}


def test_congelado_aparecen_los_de_guardar(cfg: AppConfig) -> None:
    estado = revision.EstadoRevision(congelado=True)

    pantalla = revision.componer(_imagen(), _imagen(), cfg, estado)

    assert set(pantalla.botones) == {"seguir", "aprobada", "rechazada", "salir"}


def test_sin_referencia_no_explota_y_avisa(cfg: AppConfig) -> None:
    """El dia 1 no hay foto de referencia y el programa tiene que arrancar igual."""
    estado = revision.EstadoRevision(referencia_faltante=True)

    pantalla = revision.componer(_imagen(), None, cfg, estado)

    assert pantalla.imagen.shape[1] == revision.ANCHO_LIENZO
    assert "revisar" in pantalla.botones


@pytest.mark.parametrize(
    "forma", [(600, 800, 3), (480, 640, 3), (1080, 1920, 3), (600, 800), (240, 320, 3)]
)
def test_anda_con_cualquier_resolucion_de_camara(cfg: AppConfig, forma) -> None:
    """El microscopio da 800x600, una webcam 640x480, otra 1920x1080. Todas tienen que
    entrar en el mismo lienzo sin deformarse ni desbordar."""
    pantalla = revision.componer(np.zeros(forma, np.uint8), _imagen(), cfg, revision.EstadoRevision())

    assert pantalla.imagen.shape[1] == revision.ANCHO_LIENZO
    assert pantalla.imagen.shape[0] > 0


def test_no_se_toca_la_imagen_que_entra(cfg: AppConfig) -> None:
    """La foto que se archiva tiene que ser la de la camara, sin un pixel dibujado encima."""
    vivo = _imagen()
    copia = vivo.copy()

    revision.componer(vivo, _imagen(), cfg, revision.EstadoRevision(congelado=True))

    assert np.array_equal(vivo, copia)


def test_el_encaje_respeta_la_proporcion() -> None:
    """Estirar la imagen para llenar el panel haria comparar un diente deformado contra una
    referencia sin deformar."""
    ancha = np.zeros((100, 400, 3), np.uint8)
    ancha[:, :] = 200

    panel = revision._encajar(ancha, 200, 200)

    assert panel.shape == (200, 200, 3)
    # con 4:1 metido en un cuadrado, arriba y abajo tienen que quedar bandas negras
    assert int(panel[0].max()) == 0
    assert int(panel[-1].max()) == 0
    assert int(panel[100].max()) > 0


def test_los_textos_de_pantalla_no_llevan_acentos() -> None:
    """cv2.putText usa fuentes Hershey, que NO tienen acentos: cada tilde sale como '?'.

    Es un error facil de cometer y dificil de ver en una revision de codigo, porque el
    codigo se lee perfecto y solo se rompe en la pantalla del taller.
    """
    culpables: dict[str, list[str]] = {}
    for ruta in sorted((_RAIZ / "src" / "afilado").rglob("*.py")):
        raros = sorted({c for c in ruta.read_text(encoding="utf-8") if ord(c) > 127})
        if raros:
            culpables[ruta.name] = raros

    assert not culpables, (
        "estos modulos tienen caracteres que cv2.putText dibuja como '?' y que la consola "
        f"de Windows tambien rompe: {culpables}"
    )


# ---------------------------------------------------------------------------
# MODO SIMPLE: el cartel RESULTADO con APROBADO / DESAPROBADO.
#
# Lo que se prueba es el umbral y el COLOR, porque el color es lo unico que el
# operario mira de lejos. Un verde cuando tendria que ser rojo deja pasar una
# sierra que hay que tirar.
# ---------------------------------------------------------------------------


def _veredicto(aprobada: float) -> Veredicto:
    """Un veredicto binario con la probabilidad dada para 'aprobada'."""
    gana_aprobada = aprobada >= 0.5
    return Veredicto(
        clase="aprobada" if gana_aprobada else "rechazada",
        clase_id=0 if gana_aprobada else 1,
        confianza=aprobada if gana_aprobada else 1.0 - aprobada,
        probabilidades={"aprobada": aprobada, "rechazada": 1.0 - aprobada},
    )


@pytest.mark.parametrize("probabilidad", [0.0, 0.3, 0.7, 0.95, 1.0])
def test_la_coincidencia_es_la_probabilidad_de_las_clases_sanas(
    cfg: AppConfig, probabilidad: float
) -> None:
    assert revision.coincidencia(_veredicto(probabilidad), cfg) == pytest.approx(probabilidad)


def test_sin_veredicto_no_hay_coincidencia(cfg: AppConfig) -> None:
    """Sin modelo no se inventa un numero: el cartel va a decir SIN MODELO."""
    assert revision.coincidencia(None, cfg) is None


def test_la_coincidencia_suma_todas_las_clases_sanas() -> None:
    """Si manana el esquema pasa de aprobada/rechazada a varios defectos con nombre."""
    cfg = AppConfig(
        clases=["ok", "aceptable", "fisura", "oxido"],
        clases_defecto=["fisura", "oxido"],
    )
    veredicto = Veredicto(
        clase="ok",
        clase_id=0,
        confianza=0.5,
        probabilidades={"ok": 0.5, "aceptable": 0.3, "fisura": 0.15, "oxido": 0.05},
    )

    assert revision.coincidencia(veredicto, cfg) == pytest.approx(0.8)


def test_un_veredicto_sin_desglose_igual_dice_algo(cfg: AppConfig) -> None:
    """Sin probabilidades por clase, la confianza de la clase ganadora alcanza."""
    sana = Veredicto(clase="aprobada", clase_id=0, confianza=0.9, probabilidades={})
    defectuosa = Veredicto(clase="rechazada", clase_id=1, confianza=0.9, probabilidades={})

    assert revision.coincidencia(sana, cfg) == pytest.approx(0.9)
    assert revision.coincidencia(defectuosa, cfg) == pytest.approx(0.1)


def _color_pintado(pantalla, color) -> bool:
    """True si ese color aparece de verdad en la franja del resultado.

    Se busca en toda la franja en vez de leer un pixel fijo: asi el test sigue valiendo
    cuando cambia el diseno, que es justo lo que paso. Lo que importa no es DONDE esta el
    verde sino que el verde este.
    """
    # SOLO la tarjeta de resultado: la fila de botones de abajo tiene un boton verde y uno
    # rojo fijos, asi que incluirla daria siempre positivo para los dos colores.
    desde = -(revision._ALTO_BOTONES + revision._MARGEN_SIMPLE + revision._ALTO_RESULTADO)
    hasta = -(revision._ALTO_BOTONES + revision._MARGEN_SIMPLE)
    tarjeta = pantalla.imagen[desde:hasta]
    return bool(np.any(np.all(np.abs(tarjeta.astype(int) - np.array(color)) < 14, axis=2)))


@pytest.mark.parametrize(
    "probabilidad, espera_aprobado",
    [(1.0, True), (0.85, True), (0.70, True), (0.6999, False), (0.5, False), (0.0, False)],
)
def test_el_umbral_decide_el_veredicto(
    cfg: AppConfig, probabilidad: float, espera_aprobado: bool
) -> None:
    """70% justo cuenta como APROBADO: el umbral es "al menos", no "mas de"."""
    cfg.interfaz.umbral_aprobacion = 0.70
    estado = revision.EstadoRevision(congelado=True, veredicto=_veredicto(probabilidad))

    titulo, _, color, aprobado = revision.estado_resultado(estado, cfg)

    assert aprobado is espera_aprobado
    assert titulo == ("APROBADO" if espera_aprobado else "DESAPROBADO")
    assert color == (revision._VERDE_OK if espera_aprobado else revision._ROJO_NO)


@pytest.mark.parametrize("probabilidad, espera_aprobado", [(0.95, True), (0.2, False)])
def test_el_color_del_veredicto_se_pinta_de_verdad(
    cfg: AppConfig, probabilidad: float, espera_aprobado: bool
) -> None:
    """El color es lo unico que el operario mira de lejos: tiene que estar en la imagen."""
    estado = revision.EstadoRevision(congelado=True, veredicto=_veredicto(probabilidad))
    _, _, color, _ = revision.estado_resultado(estado, cfg)

    pantalla = revision.componer_simple(_imagen(), _imagen(), cfg, estado)

    assert _color_pintado(pantalla, color)
    contrario = revision._ROJO_NO if espera_aprobado else revision._VERDE_OK
    assert not _color_pintado(pantalla, contrario), "se pinto tambien el color opuesto"


def test_el_umbral_se_puede_mover(cfg: AppConfig) -> None:
    """Subir el umbral tiene que cambiar el veredicto de la misma pieza."""
    estado = revision.EstadoRevision(congelado=True, veredicto=_veredicto(0.75))

    cfg.interfaz.umbral_aprobacion = 0.70
    assert revision.estado_resultado(estado, cfg)[3] is True
    cfg.interfaz.umbral_aprobacion = 0.90
    assert revision.estado_resultado(estado, cfg)[3] is False


def test_antes_de_revisar_no_dice_ni_aprobado_ni_desaprobado(cfg: AppConfig) -> None:
    """En vivo el cartel esta en gris: dar un veredicto sin que se lo pidan seria juzgar
    una imagen que el operario todavia no encuadro."""
    estado = revision.EstadoRevision()
    pantalla = revision.componer_simple(_imagen(), _imagen(), cfg, estado)

    titulo, _, _, aprobado = revision.estado_resultado(estado, cfg)
    assert titulo == "ESPERANDO" and aprobado is None
    assert not _color_pintado(pantalla, revision._VERDE_OK)
    assert not _color_pintado(pantalla, revision._ROJO_NO)
    # ORDENES esta aca porque es la UNICA entrada visible al historial de ordenes: la tecla
    # 'o' sola no alcanza, no esta escrita en ninguna pantalla y un operario que no la sepa
    # no puede cargar ni ver una orden. Si alguna vez se saca este boton, hay que poner otro
    # camino a la vista antes.
    assert set(pantalla.botones) == {"revisar", "ordenes", "conceptos", "salir"}


@pytest.mark.parametrize("congelado", [False, True])
def test_los_botones_del_modo_simple_no_se_pisan(cfg: AppConfig, congelado: bool) -> None:
    estado = revision.EstadoRevision(congelado=congelado, veredicto=_veredicto(0.9))

    pantalla = revision.componer_simple(_imagen(), _imagen(), cfg, estado)

    rects = list(pantalla.botones.values())
    alto, ancho = pantalla.imagen.shape[:2]
    for i, primero in enumerate(rects):
        assert 0 <= primero[0] < primero[2] <= ancho
        assert 0 <= primero[1] < primero[3] <= alto
        for segundo in rects[i + 1 :]:
            assert not _rects_se_solapan(primero, segundo), pantalla.botones


@pytest.mark.parametrize("forma", [(600, 800, 3), (480, 640, 3), (1080, 1920, 3)])
def test_el_modo_simple_anda_con_cualquier_camara(cfg: AppConfig, forma) -> None:
    pantalla = revision.componer_simple(
        np.zeros(forma, np.uint8), _imagen(), cfg, revision.EstadoRevision(congelado=True)
    )

    assert pantalla.imagen.shape[1] == revision.ANCHO_LIENZO


@pytest.mark.parametrize("alto_maximo", [900, 672, 600, 520])
def test_el_lienzo_entra_en_la_pantalla_que_se_le_diga(cfg: AppConfig, alto_maximo: int) -> None:
    """El lienzo se arma para ENTRAR, en vez de dejar que la ventana lo escale.

    Si no entra, OpenCV estira la imagen al ancho de la ventana y la fila de botones queda
    cortada abajo. Un boton que no se ve pero igual recibe clics es peor que no tenerlo.
    """
    estado = revision.EstadoRevision(congelado=True, veredicto=_veredicto(0.9))

    pantalla = revision.componer_simple(_imagen(), _imagen(), cfg, estado, alto_maximo)

    alto = pantalla.imagen.shape[0]
    assert alto <= alto_maximo, f"el lienzo mide {alto} y el maximo era {alto_maximo}"
    mas_bajo = max(rect[3] for rect in pantalla.botones.values())
    assert mas_bajo <= alto, "hay un boton dibujado fuera del lienzo"


@pytest.mark.parametrize("alto_maximo", [400, 200, 1])
def test_por_debajo_del_piso_la_pantalla_no_se_achica_mas(
    cfg: AppConfig, alto_maximo: int
) -> None:
    """Hay un piso: el cartel y los botones se respetan enteros aunque el monitor sea chico.

    Achicarlos para entrar en cualquier pantalla dejaria la herramienta sin lo unico que
    justifica esta pantalla: un resultado legible de lejos y botones que se puedan apretar.
    """
    estado = revision.EstadoRevision(congelado=True, veredicto=_veredicto(0.9))

    pantalla = revision.componer_simple(_imagen(), _imagen(), cfg, estado, alto_maximo)

    assert pantalla.imagen.shape[0] == revision.ALTO_MINIMO_LIENZO
    mas_bajo = max(rect[3] for rect in pantalla.botones.values())
    assert mas_bajo <= pantalla.imagen.shape[0]


def test_al_achicar_se_sacrifican_los_recuadros_no_el_resultado(cfg: AppConfig) -> None:
    """Lo que se achica es la imagen de la camara; el cartel y los botones no se tocan."""
    estado = revision.EstadoRevision(congelado=True, veredicto=_veredicto(0.9))

    grande = revision.componer_simple(_imagen(), _imagen(), cfg, estado, 900)
    chica = revision.componer_simple(_imagen(), _imagen(), cfg, estado, 560)

    alto_boton_grande = grande.botones["seguir"][3] - grande.botones["seguir"][1]
    alto_boton_chica = chica.botones["seguir"][3] - chica.botones["seguir"][1]

    assert alto_boton_grande == alto_boton_chica, "se achicaron los botones"
    assert chica.imagen.shape[0] < grande.imagen.shape[0], "no se achico nada"
    # la diferencia entera salio de los recuadros, no de las franjas fijas
    assert (grande.imagen.shape[0] - chica.imagen.shape[0]) == pytest.approx(
        900 - 560, abs=revision._ALTO_FIJO_SIMPLE
    )


# ---------------------------------------------------------------------------
# EVALUACION EN VIVO. El veredicto se actualiza solo, sin apretar nada, y eso
# trae dos riesgos que estos tests cubren: opinar sobre una imagen movida, y
# parpadear entre aprobado y rechazado con cada temblor de la mano.
# ---------------------------------------------------------------------------


def test_la_nitidez_cae_con_el_desenfoque() -> None:
    """Es la medida con la que se decide si vale la pena opinar.

    Medido sobre una foto real del microscopio: enfocada 94.6, con un desenfoque de 3x3
    baja a 7.1. Aca se reproduce esa caida sobre una imagen sintetica con textura.
    """
    rng = np.random.default_rng(7)
    textura = rng.integers(0, 255, (200, 200, 3), dtype=np.uint8)

    enfocada = revision.nitidez(textura)
    borrosa = revision.nitidez(cv2.GaussianBlur(textura, (9, 9), 0))

    assert enfocada > borrosa * 5, f"enfocada {enfocada:.0f}, borrosa {borrosa:.0f}"


def test_una_imagen_plana_no_tiene_nitidez() -> None:
    """Una pared lisa o la tapa puesta: nada que enfocar, nada sobre que opinar."""
    assert revision.nitidez(np.full((100, 100, 3), 128, np.uint8)) < 1.0


def test_enfocando_no_da_veredicto(cfg: AppConfig) -> None:
    """Mientras la imagen no sirve, el cartel no puede decir aprobado ni desaprobado.

    Mostrar un veredicto sobre una foto movida es peor que no mostrar nada: el operario
    no tiene forma de saber que lo que vio no valia.
    """
    estado = revision.EstadoRevision(esperando_foco=True, nitidez=8.0)

    titulo, detalle, color, aprobado = revision.estado_resultado(estado, cfg)

    assert titulo == "ENFOCANDO"
    assert aprobado is None
    assert color == revision._AMBAR
    assert "8" in detalle and "30" in detalle, "tiene que mostrar el numero medido y el minimo"


def test_enfocando_le_gana_a_un_veredicto_viejo(cfg: AppConfig) -> None:
    """Si la pieza se movio, el veredicto anterior ya no describe lo que se ve."""
    estado = revision.EstadoRevision(
        esperando_foco=True, nitidez=5.0, veredicto=_veredicto(0.99)
    )

    titulo, _, _, aprobado = revision.estado_resultado(estado, cfg)

    assert titulo == "ENFOCANDO" and aprobado is None


def test_en_vivo_con_foco_si_da_veredicto(cfg: AppConfig) -> None:
    estado = revision.EstadoRevision(
        esperando_foco=False, nitidez=95.0, veredicto=_veredicto(0.9)
    )

    titulo, _, _, aprobado = revision.estado_resultado(estado, cfg)

    assert titulo == "APROBADO" and aprobado is True


def test_el_cartel_de_enfocando_se_dibuja(cfg: AppConfig) -> None:
    estado = revision.EstadoRevision(esperando_foco=True, nitidez=12.0)

    pantalla = revision.componer_simple(_imagen(), _imagen(), cfg, estado)

    assert _color_pintado(pantalla, revision._AMBAR)
    assert not _color_pintado(pantalla, revision._VERDE_OK)
    assert not _color_pintado(pantalla, revision._ROJO_NO)


def test_sin_evaluar_en_vivo_sigue_diciendo_esperando(cfg: AppConfig) -> None:
    """El modo a pedido no cambia: sin nitidez medida, el cartel espera el boton."""
    titulo, detalle, _, _ = revision.estado_resultado(revision.EstadoRevision(), cfg)

    assert titulo == "ESPERANDO" and "REVISAR" in detalle


# ---------------------------------------------------------------------------
# MODO RECOLECCION: sin modelo entrenado. El programa no juzga, pero sigue
# siendo util --se compara a ojo contra la foto de modelo y se archiva con
# a/r-- y el medidor de foco importa MAS que con modelo: una foto movida que
# entra al dataset queda etiquetada como buena o mala sin que se vea nada.
# ---------------------------------------------------------------------------


def test_sin_modelo_no_se_inventa_un_veredicto(cfg: AppConfig) -> None:
    """Un veredicto fabricado es peor que ninguno: el operario no puede saber que no valia.

    Paso de verdad en el taller. El modelo que viajaba en el paquete estaba entrenado con
    fotos cenitales de la sierra entera, y sobre primeros planos de microscopio devolvia
    numeros al azar: 62%, 58%, 49%, 38%, 25% sobre cinco fotos de la misma pieza bien
    puesta. La pantalla mostraba DESAPROBADO 36% con las dos imagenes practicamente
    iguales.
    """
    estado = revision.EstadoRevision(congelado=True, veredicto=None)

    titulo, _, _, aprobado = revision.estado_resultado(estado, cfg)

    assert titulo == "SIN MODELO"
    assert aprobado is None, "sin modelo no se aprueba ni se desaprueba"


def test_sin_modelo_pero_enfocado_avisa_que_falta_el_modelo(cfg: AppConfig) -> None:
    """Con la nitidez ya medida en vivo, el cartel no puede volver a 'apriete REVISAR'."""
    estado = revision.EstadoRevision(esperando_foco=False, nitidez=95.0, veredicto=None)

    titulo, _, _, aprobado = revision.estado_resultado(estado, cfg)

    assert (titulo, aprobado) == ("SIN MODELO", None)


def test_sin_modelo_el_medidor_de_foco_sigue_avisando(cfg: AppConfig) -> None:
    """Es el unico aviso que queda para no archivar una foto movida."""
    estado = revision.EstadoRevision(esperando_foco=True, nitidez=9.0, veredicto=None)

    titulo, detalle, color, aprobado = revision.estado_resultado(estado, cfg)

    assert titulo == "ENFOCANDO" and aprobado is None
    assert "9" in detalle, "tiene que mostrar la nitidez medida"


def test_sin_modelo_la_pantalla_no_pinta_verde_ni_rojo(cfg: AppConfig) -> None:
    estado = revision.EstadoRevision(congelado=True, veredicto=None)

    pantalla = revision.componer_simple(_imagen(), _imagen(), cfg, estado)

    assert not _color_pintado(pantalla, revision._VERDE_OK)
    assert not _color_pintado(pantalla, revision._ROJO_NO)


# ---------------------------------------------------------------------------
# EL CARTEL DE "SIN MODELO" COMO ESTADO DE LA MEMORIA. Antes mostraba una meta
# --"aprobada 12/50"--; el taller pidio que no haya cupo que llenar, sino que el
# programa aprenda de cada foto. Lo que se informa ahora es que sabe, no cuanto
# falta para un numero inventado.
# ---------------------------------------------------------------------------


def test_sin_modelo_muestra_cuantas_fotos_van(cfg: AppConfig) -> None:
    estado = revision.EstadoRevision(
        congelado=True, conteos={"aprobada": 12, "rechazada": 8}
    )

    titulo, detalle, _, _ = revision.estado_resultado(estado, cfg)

    assert titulo == "SIN MODELO"
    assert "12" in detalle and "8" in detalle


def test_el_cartel_ya_no_muestra_ninguna_meta(cfg: AppConfig) -> None:
    """Pedido del taller: nada de "12/50". Ni con la clave vieja escrita en el config."""
    cfg.interfaz.fotos_por_clase_objetivo = 50
    estado = revision.EstadoRevision(
        congelado=True, conteos={"aprobada": 12, "rechazada": 8}
    )

    _, detalle, _, _ = revision.estado_resultado(estado, cfg)

    assert "/50" not in detalle
    assert "50" not in detalle


def test_sin_fotos_el_cartel_dice_que_hacer(cfg: AppConfig) -> None:
    """Arrancando de cero, un conteo vacio no explica de donde salen esas fotos."""
    estado = revision.EstadoRevision(congelado=True, conteos=None)

    _, detalle, _, _ = revision.estado_resultado(estado, cfg)

    assert "APROBADA" in detalle and "RECHAZADA" in detalle


def test_manda_el_resumen_de_la_memoria_si_lo_hay(cfg: AppConfig) -> None:
    """La memoria sabe algo que el conteo de carpetas no: cuanto acierta."""
    estado = revision.EstadoRevision(
        congelado=True,
        conteos={"aprobada": 12, "rechazada": 8},
        resumen_memoria="memoria: 20 fotos - acierta 17 de 20 que tiene guardadas",
    )

    _, detalle, _, _ = revision.estado_resultado(estado, cfg)

    assert "acierta 17 de 20" in detalle


def test_el_avance_no_pinta_verde_ni_rojo(cfg: AppConfig) -> None:
    """Sigue sin haber veredicto: el color tiene que ser el de espera."""
    estado = revision.EstadoRevision(congelado=True, conteos={"aprobada": 50, "rechazada": 50})

    _, _, color, aprobado = revision.estado_resultado(estado, cfg)

    assert color == revision._AMBAR and aprobado is None


# ---------------------------------------------------------------------------
# EL VEREDICTO QUE SALE DE LA MEMORIA. Mientras no haya modelo entrenado, quien
# opina es la memoria de fotos archivadas: compara contra TODAS las que el taller
# junto, no contra la unica foto de modelo que este elegida. Y cuando no le da
# para opinar, lo dice: un APROBADO salido de un empate es peor que no decir nada.
# ---------------------------------------------------------------------------


def _juicio(**kwargs) -> Juicio:
    datos = dict(
        concepto="aprobada",
        parecido=0.86,
        margen=0.12,
        confianza=0.9,
        fotos_en_memoria=24,
        vecinos=[Vecino(concepto="aprobada", archivo="a.jpg", parecido=0.86,
                        alineado=0.9, bordes=0.82)],
    )
    datos.update(kwargs)
    return Juicio(**datos)


def test_la_memoria_aprueba_y_dice_de_donde_sale(cfg: AppConfig) -> None:
    estado = revision.EstadoRevision(congelado=True, juicio=_juicio())

    titulo, detalle, color, aprobado = revision.estado_resultado(estado, cfg)

    assert titulo == "APROBADO" and aprobado is True and color == revision._VERDE_OK
    assert "aprobada" in detalle and "24 fotos guardadas" in detalle


def test_la_memoria_desaprueba_si_el_concepto_es_de_rechazo(cfg: AppConfig) -> None:
    estado = revision.EstadoRevision(congelado=True, juicio=_juicio(concepto="rechazada"))

    titulo, _, color, aprobado = revision.estado_resultado(estado, cfg)

    assert titulo == "DESAPROBADO" and aprobado is False and color == revision._ROJO_NO


def test_un_concepto_nuevo_del_taller_tambien_decide(cfg: AppConfig) -> None:
    """El taller puede crear 'diente_astillado' desde el panel; si lo marco como defecto,
    la pantalla tiene que pintarse de rojo igual que con 'rechazada'."""
    cfg.clases = ["aprobada", "rechazada", "diente_astillado"]
    cfg.clases_defecto = ["rechazada", "diente_astillado"]
    estado = revision.EstadoRevision(
        congelado=True, juicio=_juicio(concepto="diente_astillado")
    )

    titulo, detalle, _, aprobado = revision.estado_resultado(estado, cfg)

    assert titulo == "DESAPROBADO" and aprobado is False
    assert "diente_astillado" in detalle


def test_si_la_memoria_no_se_anima_no_se_inventa_un_veredicto(cfg: AppConfig) -> None:
    estado = revision.EstadoRevision(
        congelado=True,
        juicio=_juicio(concepto=None, motivo="esta muy parejo: aprobada y rechazada"),
    )

    titulo, detalle, color, aprobado = revision.estado_resultado(estado, cfg)

    assert titulo == "NO ESTOY SEGURO"
    assert aprobado is None and color == revision._AMBAR
    assert "muy parejo" in detalle


def test_cuando_le_faltan_fotos_el_cartel_no_dice_que_duda(cfg: AppConfig) -> None:
    """NO ES LO MISMO DUDAR QUE NO PODER NOMBRAR, y lo que hay que hacer es distinto.

    La memoria reconoce lo que ve --es el concepto que mas se le parece-- pero ese concepto
    no llego al minimo de fotos, asi que no puede ser un veredicto. Con el cartel de la
    duda el operario no tenia como saber que alcanzaba con archivar UNA foto para
    destrabarlo: se quedaba mirando "NO ESTOY SEGURO" en todos los dientes.
    """
    estado = revision.EstadoRevision(
        congelado=True,
        juicio=_juicio(
            concepto=None,
            falta_fotos="Sierra_Nueva_TP",
            motivo="se parece a Sierra_Nueva_TP, que tiene 2 de las 3 fotos que hacen "
                   "falta para decidir: sacale una mas y archivala ahi",
        ),
    )

    titulo, detalle, color, aprobado = revision.estado_resultado(estado, cfg)

    assert titulo == "FALTAN FOTOS"
    assert aprobado is None and color == revision._AMBAR
    assert "Sierra_Nueva_TP" in detalle and "2 de las 3" in detalle


def test_sin_vecinos_el_cartel_dice_que_falta_memoria(cfg: AppConfig) -> None:
    estado = revision.EstadoRevision(
        congelado=True,
        juicio=_juicio(concepto=None, vecinos=[], motivo="la memoria todavia no tiene fotos"),
    )

    titulo, _, _, aprobado = revision.estado_resultado(estado, cfg)

    assert titulo == "SIN MEMORIA" and aprobado is None


def test_la_memoria_le_gana_al_parecido_contra_una_sola_foto(cfg: AppConfig) -> None:
    """Treinta fotos archivadas dicen mas que la unica foto de modelo que este elegida."""
    estado = revision.EstadoRevision(
        congelado=True, juicio=_juicio(concepto="rechazada"), parecido=0.95
    )

    titulo, detalle, _, _ = revision.estado_resultado(estado, cfg)

    assert titulo == "DESAPROBADO"
    assert "foto de modelo" not in detalle


def test_el_modelo_entrenado_le_gana_a_la_memoria(cfg: AppConfig) -> None:
    """El orden es: modelo entrenado, memoria, parecido. La pantalla dice cual fue."""
    estado = revision.EstadoRevision(
        congelado=True,
        veredicto=Veredicto(clase="aprobada", clase_id=0, confianza=0.9,
                            probabilidades={"aprobada": 0.9, "rechazada": 0.1}),
        juicio=_juicio(concepto="rechazada"),
    )

    titulo, detalle, _, _ = revision.estado_resultado(estado, cfg)

    assert titulo == "APROBADO"
    assert "modelo entrenado" in detalle


def test_la_segunda_linea_dice_cuanto_acierta_y_donde_mirar(cfg: AppConfig) -> None:
    estado = revision.EstadoRevision(
        congelado=True, juicio=_juicio(confianza=0.83, zona="arriba a la derecha")
    )

    extra = revision.detalle_extra(estado, cfg)

    assert "83%" in extra and "arriba a la derecha" in extra


def test_sin_con_que_medir_la_segunda_linea_lo_dice(cfg: AppConfig) -> None:
    """No se muestra un porcentaje de confianza inventado cuando hay pocas fotos."""
    estado = revision.EstadoRevision(congelado=True, juicio=_juicio(confianza=None, zona=None))

    extra = revision.detalle_extra(estado, cfg)

    assert "pocas fotos" in extra


def test_sin_veredicto_de_la_memoria_no_hay_segunda_linea(cfg: AppConfig) -> None:
    estado = revision.EstadoRevision(congelado=True, parecido=0.8)

    assert revision.detalle_extra(estado, cfg) is None


def test_la_pantalla_entera_se_arma_con_el_veredicto_de_la_memoria(cfg: AppConfig) -> None:
    estado = revision.EstadoRevision(
        congelado=True, juicio=_juicio(confianza=0.8, zona="en el centro")
    )

    pantalla = revision.componer_simple(_imagen(), _imagen(), cfg, estado, 672)

    assert pantalla.imagen.shape[0] == 672
    assert _color_pintado(pantalla, revision._VERDE_OK)


# ---------------------------------------------------------------------------
# EL ANALISIS POR DIENTE. Con dos dientes en la imagen no hay UN veredicto: hay
# uno por diente, cada uno sobre su recuadro, y el cartel grande pasa a ser el
# resumen. Un APROBADO enorme sobre una foto con un diente bueno y uno roto
# seria mentira.
# ---------------------------------------------------------------------------


def _en_pantalla(**kwargs) -> revision.DienteEnPantalla:
    datos = dict(caja=(10, 10, 100, 100), parecido=0.9, aprobado=True, concepto="afilado")
    datos.update(kwargs)
    return revision.DienteEnPantalla(**datos)


def test_con_un_solo_diente_el_cartel_es_el_de_siempre(cfg: AppConfig) -> None:
    estado = revision.EstadoRevision(
        congelado=True, dientes=[_en_pantalla()],
        juicio=Juicio(concepto="aprobada", parecido=0.9, fotos_en_memoria=8,
                      vecinos=[Vecino(concepto="aprobada", archivo="a.jpg", parecido=0.9,
                                      alineado=0.9, bordes=0.9)]),
    )

    titulo, _, _, aprobado = revision.estado_resultado(estado, cfg)

    assert titulo == "APROBADO" and aprobado is True


def test_con_dos_dientes_el_cartel_resume(cfg: AppConfig) -> None:
    estado = revision.EstadoRevision(congelado=True, dientes=[
        _en_pantalla(aprobado=True),
        _en_pantalla(caja=(200, 10, 300, 100), aprobado=False, concepto="roto"),
    ])

    titulo, detalle, color, aprobado = revision.estado_resultado(estado, cfg)

    assert titulo == "2 DIENTES"
    assert "1 bien" in detalle and "1 para rechazar" in detalle
    # Alcanza uno malo para que la sierra no pase: el color manda al rojo.
    assert color == revision._ROJO_NO and aprobado is False


def test_dos_dientes_buenos_pintan_verde(cfg: AppConfig) -> None:
    estado = revision.EstadoRevision(congelado=True, dientes=[
        _en_pantalla(), _en_pantalla(caja=(200, 10, 300, 100)),
    ])

    _, _, color, aprobado = revision.estado_resultado(estado, cfg)

    assert color == revision._VERDE_OK and aprobado is True


def test_un_diente_sin_decidir_no_deja_pasar_la_sierra(cfg: AppConfig) -> None:
    estado = revision.EstadoRevision(congelado=True, dientes=[
        _en_pantalla(), _en_pantalla(caja=(200, 10, 300, 100), aprobado=None, concepto=None),
    ])

    _, detalle, color, aprobado = revision.estado_resultado(estado, cfg)

    assert "1 sin decidir" in detalle
    assert color == revision._AMBAR and aprobado is None


def test_la_segunda_linea_dice_cual_se_guarda(cfg: AppConfig) -> None:
    estado = revision.EstadoRevision(congelado=True, dientes=[
        _en_pantalla(elegido=False),
        _en_pantalla(caja=(200, 10, 300, 100), elegido=True),
    ])

    extra = revision.detalle_extra(estado, cfg)

    assert "diente 2" in extra and "1 2" in extra


def test_el_recuadro_de_cada_diente_se_dibuja(cfg: AppConfig) -> None:
    """Dos cajas chicas sobre la imagen: tienen que aparecer el verde y el rojo."""
    estado = revision.EstadoRevision(congelado=True, dientes=[
        _en_pantalla(caja=(20, 20, 200, 300), aprobado=True),
        _en_pantalla(caja=(380, 20, 600, 300), aprobado=False, concepto="roto"),
    ])

    pantalla = revision.componer_simple(_imagen(), _imagen(), cfg, estado, 672)

    # _color_pintado mira solo la tarjeta del resultado; los recuadros van sobre la foto.
    for color in (revision._VERDE_OK, revision._ROJO_NO):
        assert _pintado_en_la_foto(pantalla, color) > 500, f"no se dibujo el recuadro {color}"


def test_un_diente_que_ocupa_toda_la_foto_no_lleva_recuadro(cfg: AppConfig) -> None:
    """Seria el borde del panel: no agrega nada y tapa la imagen."""
    imagen = _imagen()
    alto, ancho = imagen.shape[:2]
    estado = revision.EstadoRevision(
        congelado=True, dientes=[_en_pantalla(caja=(0, 0, ancho, alto))]
    )

    pantalla = revision.componer_simple(imagen, imagen, cfg, estado, 672)

    assert pantalla.imagen.shape[0] == 672


def test_con_dos_dientes_la_derecha_muestra_un_ejemplo_de_cada_uno(cfg: AppConfig) -> None:
    ejemplo_a = np.full((80, 100, 3), 200, np.uint8)
    ejemplo_b = np.full((80, 100, 3), 60, np.uint8)
    estado = revision.EstadoRevision(congelado=True, dientes=[
        _en_pantalla(ejemplo=ejemplo_a, concepto="afilado"),
        _en_pantalla(caja=(380, 20, 600, 300), ejemplo=ejemplo_b, concepto="roto",
                     aprobado=False),
    ])

    pantalla = revision.componer_simple(_imagen(), _imagen(), cfg, estado, 672)

    # Las dos fotos de ejemplo tienen que estar en la mitad derecha del lienzo.
    derecha = pantalla.imagen[:, revision.ANCHO_LIENZO // 2:]
    assert (np.abs(derecha.astype(int) - 200) < 12).any()
    assert (np.abs(derecha.astype(int) - 60) < 12).any()


def _pintado_en_la_foto(pantalla, color) -> int:
    """Cuantos pixeles de ese color hay SOBRE LA FOTO.

    No se puede mirar el lienzo entero: la fila de botones de abajo tiene un boton verde y
    uno rojo fijos, asi que daria positivo siempre.
    """
    arriba = pantalla.imagen[: int(pantalla.imagen.shape[0] * 0.62)]
    return int((arriba == np.array(color, np.uint8)).all(axis=2).sum())


def test_un_recuadro_que_abarca_casi_todo_no_se_dibuja(cfg: AppConfig) -> None:
    """Paso en el taller: el programa no logro separar el diente, devolvio la foto entera
    y la pantalla mostro un recuadro gigante alrededor de todo. No dice cual diente se
    esta mirando --no hay otro-- tapa la pieza y parece que el programa se rompio."""
    imagen = _imagen()
    alto, ancho = imagen.shape[:2]
    estado = revision.EstadoRevision(
        congelado=True,
        dientes=[_en_pantalla(caja=(0, int(alto * 0.15), int(ancho * 0.9), alto))],
    )

    pantalla = revision.componer_simple(imagen, imagen, cfg, estado, 672)

    assert _pintado_en_la_foto(pantalla, revision._VERDE_OK) < 500,         "no tendria que haberse dibujado el recuadro"


def test_un_recuadro_chico_si_se_dibuja(cfg: AppConfig) -> None:
    """El otro lado: cuando senala un pedazo de la foto, el recuadro es util."""
    imagen = _imagen()
    alto, ancho = imagen.shape[:2]
    estado = revision.EstadoRevision(
        congelado=True,
        dientes=[_en_pantalla(caja=(int(ancho * 0.2), int(alto * 0.2),
                                    int(ancho * 0.6), int(alto * 0.7)))],
    )

    pantalla = revision.componer_simple(imagen, imagen, cfg, estado, 672)

    assert _pintado_en_la_foto(pantalla, revision._VERDE_OK) > 500


def test_con_dos_dientes_los_recuadros_se_dibujan_aunque_sean_grandes(cfg: AppConfig) -> None:
    """Aca si hacen falta: son los que dicen CUAL es cual."""
    imagen = _imagen()
    alto, ancho = imagen.shape[:2]
    estado = revision.EstadoRevision(congelado=True, dientes=[
        _en_pantalla(caja=(0, 0, ancho // 2, alto)),
        _en_pantalla(caja=(ancho // 2, 0, ancho, alto), aprobado=False, concepto="roto"),
    ])

    pantalla = revision.componer_simple(imagen, imagen, cfg, estado, 672)

    for color in (revision._VERDE_OK, revision._ROJO_NO):
        assert _pintado_en_la_foto(pantalla, color) > 500


def test_el_cartel_de_un_diente_no_contradice_a_su_recuadro() -> None:
    """Paso con las fotos del taller: un diente cuya foto archivada mas parecida era
    'mal_afilado' al 84% salia con el recuadro ROJO y el cartel diciendo APROBADO 84%.

    El cartel recalculaba el veredicto a partir del porcentaje suelto --84% pasa el 70%--
    sin mirar EN QUE concepto habia caido, que es justo lo que hace el recuadro."""
    cfg = AppConfig(clases=["afilado", "mal_afilado"], clases_defecto=["mal_afilado"])
    diente = revision.DienteEnPantalla(
        caja=(10, 10, 100, 100), parecido=0.84, aprobado=False, concepto="mal_afilado",
    )
    estado = revision.EstadoRevision(congelado=True, parecido=0.84, dientes=[diente])

    titulo, detalle, color, aprobado = revision.estado_resultado(estado, cfg)

    assert titulo == "DESAPROBADO" and aprobado is False
    assert color == revision._color_de(diente)
    assert "mal_afilado" in detalle and "84%" in detalle


def test_con_un_diente_bueno_el_cartel_lo_aprueba_igual() -> None:
    cfg = AppConfig(clases=["afilado", "mal_afilado"], clases_defecto=["mal_afilado"])
    diente = revision.DienteEnPantalla(
        caja=(10, 10, 100, 100), parecido=0.91, aprobado=True, concepto="afilado",
    )
    estado = revision.EstadoRevision(congelado=True, parecido=0.91, dientes=[diente])

    titulo, _detalle, color, aprobado = revision.estado_resultado(estado, cfg)

    assert titulo == "APROBADO" and aprobado is True
    assert color == revision._color_de(diente)


def test_un_diente_sin_veredicto_deja_hablar_al_cartel_de_siempre() -> None:
    """Si el diente no opina, el cartel tiene que seguir diciendo lo que decia antes:
    cuanto falta para que la memoria pueda juzgar, o el parecido sin disfrazarlo."""
    cfg = AppConfig(clases=["afilado"], clases_defecto=[])
    cfg.interfaz.veredicto_por_parecido = False
    diente = revision.DienteEnPantalla(caja=(10, 10, 100, 100), parecido=0.55)
    estado = revision.EstadoRevision(congelado=True, parecido=0.55, dientes=[diente])

    titulo, detalle, _color, aprobado = revision.estado_resultado(estado, cfg)

    assert titulo.startswith("PARECIDO") and aprobado is None
    assert "todavia no es un veredicto" in detalle


def test_el_cartel_dice_cual_foto_de_modelo_dio_el_numero() -> None:
    """El porcentaje es el MEJOR de toda la galeria, y la cabecera nombra la que eligio el
    operario con 'm'. Medido sobre una foto del taller contra los tres modelos reales: el
    maximo (80%) salia de modelo_20261112_161523 y contra la foto nombrada arriba daba
    62%, o sea el veredicto al reves. El cartel tiene que nombrar la que dio el numero."""
    cfg = AppConfig(clases=["afilado", "mal_afilado"], clases_defecto=["mal_afilado"])
    estado = revision.EstadoRevision(congelado=True)
    estado.dientes = [
        revision.DienteEnPantalla(
            caja=(10, 10, 100, 100), parecido=0.7969, aprobado=True,
            modelo="modelo_20261112_161523.jpg",
        )
    ]

    titulo, detalle, _color, _ok = revision.estado_resultado(estado, cfg)

    assert titulo == "APROBADO"
    assert "80%" in detalle
    assert "modelo_20261112_161523.jpg" in detalle


def test_cuando_no_encuentra_el_diente_la_pantalla_lo_dice() -> None:
    """El operario no tenia como distinguir los dos casos, y el numero significa otra cosa
    en cada uno. Medido sobre las 14 fotos del taller comparando cada una contra las otras
    trece: las 10 que salieron del cuadro entero dan 81.6%-92.1% y los 4 recortes de
    diente 39.0%-68.6%, siendo todas la misma pieza para el. Lo que separa esos dos grupos
    es el encuadre, no el filo."""
    cfg = AppConfig(clases=["afilado"], clases_defecto=[])
    cfg.interfaz.recuadros_de_diente = True
    entero = revision.DienteEnPantalla(
        caja=(0, 0, 640, 480), parecido=0.88, aprobado=True, entero=True,
    )
    estado = revision.EstadoRevision(congelado=True, parecido=0.88, dientes=[entero])

    assert "NO ENCUENTRO EL DIENTE" in (revision.detalle_extra(estado, cfg) or "")


def test_con_los_recuadros_apagados_ese_aviso_no_aparece() -> None:
    """Con interfaz.recuadros_de_diente en false la pieza es la foto A PROPOSITO, asi que
    avisar seria un cartel permanente que el operario no puede obedecer."""
    cfg = AppConfig(clases=["afilado"], clases_defecto=[])
    assert cfg.interfaz.recuadros_de_diente is False, "de fabrica van apagados"
    entero = revision.DienteEnPantalla(
        caja=(0, 0, 640, 480), parecido=0.88, aprobado=True, entero=True,
    )
    estado = revision.EstadoRevision(congelado=True, parecido=0.88, dientes=[entero])

    assert "NO ENCUENTRO EL DIENTE" not in (revision.detalle_extra(estado, cfg) or "")


def test_con_el_diente_encontrado_no_aparece_ese_aviso() -> None:
    cfg = AppConfig(clases=["afilado"], clases_defecto=[])
    diente = revision.DienteEnPantalla(
        caja=(100, 80, 300, 360), parecido=0.88, aprobado=True,
    )
    estado = revision.EstadoRevision(congelado=True, parecido=0.88, dientes=[diente])

    assert "NO ENCUENTRO EL DIENTE" not in (revision.detalle_extra(estado, cfg) or "")


def test_el_porcentaje_solo_dice_asi_de_parejo_si_lo_midio_asi(cfg: AppConfig) -> None:
    """EL MISMO NUMERO MAL NOMBRADO FUE LO QUE FRENO EL TALLER EL 16/11/2026.

    Con pocas fotos la memoria no puede medir una banda alrededor de este margen: lo que
    devuelve es su acierto global. Llamarlo "asi de parejo" le pone al numero un nombre que
    no le corresponde, y el operario lee que el programa midio algo que no midio.
    """
    con_banda = revision.EstadoRevision(
        congelado=True,
        juicio=_juicio(confianza=0.84, confianza_por_banda=True),
    )
    sin_banda = revision.EstadoRevision(
        congelado=True,
        juicio=_juicio(confianza=0.77, confianza_por_banda=False),
    )

    assert "asi de parejo" in str(revision.detalle_extra(con_banda, cfg))
    extra = str(revision.detalle_extra(sin_banda, cfg))
    assert "asi de parejo" not in extra
    assert "77% de las veces que decide" in extra


def test_en_modo_revision_los_botones_de_guardar_son_conceptos_de_verdad(
    cfg: AppConfig,
) -> None:
    """UN BOTON QUE NO HACE NADA ES UNA PROMESA QUE EL PROGRAMA NO CUMPLE.

    Los dos botones de guardar de la pantalla de revision estaban clavados en las claves
    "aprobada" y "rechazada". El bucle archiva con `accion in cfg.clases`, asi que con los
    conceptos de verdad del taller --Sierra_Afilada, Dientes_rotos, Diente_sin_placa,
    Sierra_Nueva_TP-- esas dos claves no son ningun concepto: el operario apretaba GUARDAR
    APROBADA, no pasaba nada y la pantalla no decia por que. La tecla 'a' si andaba, porque
    sale de _destinos_rapidos(). La pantalla simple ya seguia a los conceptos; esta no.
    """
    estado = revision.EstadoRevision(
        congelado=True,
        botones_guardar=[
            ("Sierra_Afilada", "GUARDAR SIERRA_AFILADA", False),
            ("Dientes_rotos", "GUARDAR DIENTES_ROTOS", True),
        ],
    )

    pantalla = revision.componer(_imagen(), _imagen(), cfg, estado)

    assert "Sierra_Afilada" in pantalla.botones
    assert "Dientes_rotos" in pantalla.botones
    assert "aprobada" not in pantalla.botones
    assert "rechazada" not in pantalla.botones


# ------------------------------------------------ la sierra completa frena la pantalla

def _texto_de_los_botones(cfg: AppConfig, estado, monkeypatch) -> dict:
    """{texto del boton: (rect, tamano con que se ESCRIBIO)}, preguntandole al pincel.

    El rect sale de Pantalla.botones, pero el tamano con que se dibuja el texto lo decide
    la pasada de Pillow y no vuelve en ninguna lista: se le pregunta al pincel, que es el
    que de verdad lo pone en pantalla.
    """
    from afilado import tipografia

    escritos: dict = {}
    original = tipografia.Pincel.texto

    def espiar(self, texto, org, color, tamano, negrita=False):
        escritos[texto] = tamano
        return original(self, texto, org, color, tamano, negrita)

    monkeypatch.setattr(tipografia.Pincel, "texto", espiar)
    pantalla = revision.componer_simple(_imagen(), _imagen(), cfg, estado, 672)
    return {
        texto: (rect, escritos.get(texto))
        for texto, rect in (
            ("VOLVER A LA ORDEN", pantalla.botones.get("volver_a_la_orden")),
            ("REVISAR", pantalla.botones.get("revisar")),
            ("SALIR", pantalla.botones.get("salir")),
            ("ORDENES", pantalla.botones.get("ordenes")),
            ("CONCEPTOS", pantalla.botones.get("conceptos")),
        ) if rect is not None
    }


def test_con_la_sierra_completa_la_pantalla_ofrece_volver_a_la_orden(
    cfg: AppConfig,
) -> None:
    """LO QUE PIDIO EL TALLER: "hace un boton para poder volver a la orden".

    Hasta ahora, cuando se terminaban los dientes de la sierra, la unica salida eran tres
    teclas que nombraba un cartel que se borra a los segundos: 'o' para el historial, ENTER
    para retomar la orden y recien ahi 's' para la sierra siguiente. El que no leia el
    cartel a tiempo se quedaba delante de una pantalla que parecia andar.

    Y ANOTAR DIENTE SE VA: con la sierra completa, anotar a mano no puede anotar nada
    --Orden.anotar() devuelve None-- y un boton que no puede hacer su trabajo es lo mismo
    que un boton que no hace nada.
    """
    estado = revision.EstadoRevision(
        orden_resumen="ORDEN 1234   -   sierra 1 de 1   -   diente 7 de 7",
        sierra_completa=True,
    )

    pantalla = revision.componer_simple(_imagen(), _imagen(), cfg, estado, 672)

    assert "volver_a_la_orden" in pantalla.botones
    assert "anotar" not in pantalla.botones
    # REVISAR sigue estando: congelar no anota nada, y el operario puede querer archivar
    # una foto mas para que la memoria aprenda.
    assert "revisar" in pantalla.botones


def test_sin_sierra_completa_la_pantalla_es_la_de_siempre(cfg: AppConfig) -> None:
    """La contracara. Con dientes por revisar, el boton grande es REVISAR y el de anotar a
    mano esta: si VOLVER A LA ORDEN apareciera siempre, le robaria el lugar a los dos
    botones que el operario usa en cada diente."""
    estado = revision.EstadoRevision(
        orden_resumen="ORDEN 1234   -   sierra 1 de 1   -   diente 3 de 7",
    )

    pantalla = revision.componer_simple(_imagen(), _imagen(), cfg, estado, 672)

    assert "volver_a_la_orden" not in pantalla.botones
    assert "anotar" in pantalla.botones


def test_sin_orden_abierta_no_se_ofrece_volver_a_ninguna_orden(cfg: AppConfig) -> None:
    """Sin orden abierta no hay a donde volver, asi que el boton no va aunque el estado
    viniera con la bandera puesta: un boton que lleva a una pantalla vacia --o peor, al
    formulario de orden nueva-- es una promesa que el programa no cumple."""
    estado = revision.EstadoRevision(orden_resumen="", sierra_completa=True)

    pantalla = revision.componer_simple(_imagen(), _imagen(), cfg, estado, 672)

    assert "volver_a_la_orden" not in pantalla.botones


def test_con_la_sierra_completa_ningun_boton_se_monta_sobre_otro(
    cfg: AppConfig, monkeypatch
) -> None:
    """EL BOTON NUEVO NO PUEDE EMPUJAR A LOS QUE YA ESTABAN. La barra tiene 1280 px y ya
    estaba justa: medido, VOLVER A LA ORDEN ocupa 286 px en cuerpo 24 y REVISAR 132 en 21,
    asi que la izquierda termina en x=448, y los de la derecha arrancan en x=827 (ORDENES)
    y x=979 (CONCEPTOS). Si un dia alguien alarga el texto, esta prueba lo frena antes de
    que el clic en SALIR caiga sobre otro boton.

    Y DE PASO SE COMPRUEBA QUE CADA TEXTO SE ESCRIBE CON EL CUERPO CON QUE SE MIDIO SU
    RECUADRO. La pasada de texto sacaba el cuerpo del NOMBRE del boton --24 si decia
    REVISAR, 21 si no-- y con la sierra completa esos dos cuerpos se dan vuelta: REVISAR
    pasa a 21 y VOLVER A LA ORDEN a 24. Con la regla vieja los dos quedaban escritos con el
    cuerpo del otro, descentrados adentro de su propio recuadro.
    """
    from afilado import tipografia

    estado = revision.EstadoRevision(
        orden_resumen="ORDEN 1234   -   sierra 1 de 1   -   diente 7 de 7",
        sierra_completa=True,
    )

    puestos = _texto_de_los_botones(cfg, estado, monkeypatch)

    assert "VOLVER A LA ORDEN" in puestos, f"no se dibujo el boton: {list(puestos)}"
    for texto, (rect, tamano) in puestos.items():
        assert tamano is not None, f"{texto} tiene recuadro y no se escribio"
        ancho, _ = tipografia.medir(texto, tamano, negrita=True)
        # El recuadro es el texto mas el aire de los dos lados, ni mas ni menos: si el
        # cuerpo con que se escribio no fuera el mismo con que se midio, esto no da.
        assert rect[2] - rect[0] == ancho + 2 * revision._RELLENO_BOTON, texto

    # Y ninguno pisa a ninguno.
    cajas = sorted((rect for rect, _ in puestos.values()), key=lambda r: r[0])
    for izquierda, derecha in zip(cajas, cajas[1:]):
        assert izquierda[2] <= derecha[0], f"{izquierda} se monta sobre {derecha}"


def test_un_cartel_que_no_entra_suelta_lo_de_atras_y_no_lo_de_adelante() -> None:
    """UN CARTEL CORTADO NO SE LEE, Y SE CORTA POR LOS DOS LADOS: va centrado, asi que si
    sobra ancho se pierde tambien la parte que si entraba.

    El numero de orden lo teclea el operario y el formulario no le pone tope, asi que el
    nombre del informe --que sale de ese numero-- puede ser largo. Medido en cuerpo 22
    negrita contra los 1244 px que entran: con el numero de hoy del taller el cartel entero
    mide 818 px, y con un numero de 39 caracteres llega a 1440.

    Lo que se suelta es lo de ATRAS, que es lo menos importante. Lo de adelante --que la
    sierra termino, que falta la foto de prueba-- no se suelta nunca: son las dos cosas que
    el operario tiene que hacer.
    """
    largo = "informe en informe_OA_2026-11-17_Aserradero_Los_Cedros_SRL.txt"

    corto = revision.cartel_que_entra(["SIERRA 1 COMPLETA", "", "informe en informe_123.txt"])
    assert corto == "SIERRA 1 COMPLETA - informe en informe_123.txt"

    apretado = revision.cartel_que_entra(
        ["ORDEN COMPLETA - no queda ninguna sierra", "SIN FOTO DE PRUEBA", largo]
    )
    assert apretado == "ORDEN COMPLETA - no queda ninguna sierra - SIN FOTO DE PRUEBA"

    # Y lo que queda entra de verdad, medido con la misma regla con que se dibuja.
    for texto in (corto, apretado):
        ancho, _ = tipografia.medir(texto, revision._CUERPO_CARTEL, negrita=True)
        assert ancho <= revision._TOPE_CARTEL, texto

    # El caso extremo: una sola parte que no entra igual se devuelve, porque soltarla
    # dejaria la pantalla sin decir nada. Vale mas un cartel cortado que ninguno.
    unica = revision.cartel_que_entra(["A" * 400])
    assert unica == "A" * 400


# ------------------------------------------------ el boton de criticar el veredicto


def _un_diente(concepto: str = "rechazada", parecido: float = 0.76,
               aprobado: bool = False) -> revision.DienteEnPantalla:
    return revision.DienteEnPantalla(
        caja=(0, 0, 640, 480), parecido=parecido, aprobado=aprobado,
        concepto=concepto, elegido=True, entero=True,
    )


def test_con_un_veredicto_en_pantalla_hay_boton_para_criticarlo(cfg: AppConfig) -> None:
    """Es lo que el taller pidio: poder decirle al programa que se equivoco."""
    estado = revision.EstadoRevision(
        orden_resumen="ORDEN 5113546   -   sierra 1 de 3   -   diente 10 de 24",
        se_puede_criticar=True,
        dientes=[_un_diente()],
    )

    pantalla = revision.componer_simple(_imagen(), _imagen(), cfg, estado, 672)

    assert "criticar" in pantalla.botones


def test_sin_veredicto_no_hay_boton_de_criticar(cfg: AppConfig) -> None:
    """Un boton para discutir con quien no dijo nada no tiene con que llenar la critica:
    quedaria un renglon en el cuaderno con la columna de 'que decia' vacia."""
    estado = revision.EstadoRevision(se_puede_criticar=False, dientes=[_un_diente()])

    pantalla = revision.componer_simple(_imagen(), _imagen(), cfg, estado, 672)

    assert "criticar" not in pantalla.botones


def test_el_cartel_manda_sobre_el_diente_que_haya_adentro(cfg: AppConfig) -> None:
    """ESTO YA SE DIBUJO MAL UNA VEZ. Con un diente juzgado adentro del estado pero sin la
    nitidez medida, la pantalla muestra ESPERANDO --el cartel se decide por prioridad, no
    por los dientes-- y el boton de criticar aparecia igual. La critica habria quedado
    anotada contra un veredicto que el operario no vio en ninguna parte."""
    sin_nitidez = revision.EstadoRevision(dientes=[_un_diente()])
    con_nitidez = revision.EstadoRevision(dientes=[_un_diente()], nitidez=280.0)

    assert revision.estado_resultado(sin_nitidez, cfg)[0] == "ESPERANDO"
    assert revision.cartel_del_veredicto(sin_nitidez, cfg) is None
    assert revision.cartel_del_veredicto(con_nitidez, cfg) == "DESAPROBADO"


@pytest.mark.parametrize("cartel", ["ESPERANDO", "ENFOCANDO", "SIN MODELO", "SIN MEMORIA",
                                    "NO ESTOY SEGURO", "FALTAN FOTOS"])
def test_los_carteles_que_no_son_veredicto_no_se_critican(cartel: str) -> None:
    """Son los seis en los que la pantalla dice que NO esta opinando sobre la pieza. La
    lista vive al lado de los carteles para que un cartel nuevo no se cuele como veredicto
    sin que nadie lo decida."""
    assert cartel in revision._CARTELES_SIN_VEREDICTO


def test_el_boton_de_criticar_no_echa_al_de_conceptos(cfg: AppConfig) -> None:
    """A dos de los cuatro conceptos del taller SOLO se llega por el panel de CONCEPTOS:
    las teclas rapidas alcanzan al primer concepto sano y al primero de defecto. Si
    CRITICAR se estirara hasta la derecha, CONCEPTOS --que pide lugar despues-- se caeria
    de la barra sin que nada lo avise, y criticar tiene tecla mientras que esos dos
    conceptos se quedarian sin camino."""
    cfg.clases = ["Dientes_rotos", "Sierra_Nueva_TP", "Diente_sin_placa", "Sierra_Afilada"]
    cfg.clases_defecto = ["Dientes_rotos", "Diente_sin_placa"]
    estado = revision.EstadoRevision(
        congelado=True,
        se_puede_criticar=True,
        dientes=[_un_diente(concepto="Dientes_rotos")],
        botones_guardar=[
            ("Sierra_Nueva_TP", "GUARDAR SIERRA_NUEVA_TP", False),
            ("Dientes_rotos", "GUARDAR DIENTES_ROTOS", True),
        ],
    )

    pantalla = revision.componer_simple(_imagen(), _imagen(), cfg, estado, 672)

    # Con los nombres del taller la barra congelada ya esta llena: CRITICAR no entra, y es
    # CRITICAR el que se cae, no CONCEPTOS.
    assert "conceptos" in pantalla.botones
    assert "criticar" not in pantalla.botones


def test_el_boton_de_criticar_que_no_entra_queda_nombrado_con_su_tecla(
    cfg: AppConfig, monkeypatch
) -> None:
    """Si no se dice en ningun lado, para el operario esa pantalla no existe."""
    cfg.clases = ["Dientes_rotos", "Sierra_Nueva_TP", "Diente_sin_placa", "Sierra_Afilada"]
    cfg.clases_defecto = ["Dientes_rotos", "Diente_sin_placa"]
    estado = revision.EstadoRevision(
        congelado=True,
        se_puede_criticar=True,
        dientes=[_un_diente(concepto="Dientes_rotos")],
        botones_guardar=[
            ("Sierra_Nueva_TP", "GUARDAR SIERRA_NUEVA_TP", False),
            ("Dientes_rotos", "GUARDAR DIENTES_ROTOS", True),
        ],
    )

    escritos: list[str] = []
    original = tipografia.Pincel.texto

    def espiar(self, texto, org, color, tamano, negrita=False):
        escritos.append(texto)
        return original(self, texto, org, color, tamano, negrita)

    monkeypatch.setattr(tipografia.Pincel, "texto", espiar)
    revision.componer_simple(_imagen(), _imagen(), cfg, estado, 672)

    ayuda = [t for t in escritos if t.startswith("teclas:")]
    assert ayuda, f"no se escribio el renglon de ayuda: {escritos}"
    assert "k criticar" in ayuda[0]


def test_sin_veredicto_la_tecla_de_criticar_no_se_nombra(cfg: AppConfig, monkeypatch) -> None:
    """Nombrar la tecla cuando no hay nada que contradecir es prometer una pantalla que no
    se va a abrir."""
    cfg.clases = ["Dientes_rotos", "Sierra_Nueva_TP", "Diente_sin_placa", "Sierra_Afilada"]
    cfg.clases_defecto = ["Dientes_rotos", "Diente_sin_placa"]
    estado = revision.EstadoRevision(
        congelado=True,
        se_puede_criticar=False,
        botones_guardar=[
            ("Sierra_Nueva_TP", "GUARDAR SIERRA_NUEVA_TP", False),
            ("Dientes_rotos", "GUARDAR DIENTES_ROTOS", True),
        ],
    )

    escritos: list[str] = []
    original = tipografia.Pincel.texto

    def espiar(self, texto, org, color, tamano, negrita=False):
        escritos.append(texto)
        return original(self, texto, org, color, tamano, negrita)

    monkeypatch.setattr(tipografia.Pincel, "texto", espiar)
    revision.componer_simple(_imagen(), _imagen(), cfg, estado, 672)

    assert not any("criticar" in t for t in escritos)
