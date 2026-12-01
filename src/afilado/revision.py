"""Pantalla de revision: lo que ve la camara al lado de una pieza aprobada.

POR QUE ESTA PANTALLA Y NO LA DE SIEMPRE
----------------------------------------
Con el microscopio, la imagen solo sirve cuando el diente esta bien encuadrado y enfocado.
Juzgar todos los frames --como hace el modo clasico-- significa juzgar sobre todo imagenes
movidas, a medio encuadrar, de la mesa o del dedo del operario. El veredicto parpadearia
sin sentido y el operario aprenderia a ignorarlo, que es la peor forma de perder una
herramienta de control.

Aca el programa no opina hasta que se lo piden: el operario acomoda la pieza, aprieta
REVISAR, y RECIEN AHI se congela ese frame y se analiza. Lo que queda en pantalla es una
foto quieta con su veredicto, que se puede mirar con calma y comparar con la referencia de
al lado.

Este modulo NO abre ventanas ni lee teclas: solo compone la imagen y devuelve donde quedaron
los botones, para que run_live resuelva los clics. Asi se puede probar sin pantalla.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np

from . import tipografia
from .config import AppConfig
from .memoria import Juicio
from .overlay import _color_texto, _tamano_texto, texto_con_fondo
from .tipos import Veredicto

# Ancho al que se compone la pantalla. Fijo a proposito: el monitor del taller es chico y
# una pantalla de 1620 px --dos paneles de 800 lado a lado-- no entraria. Cada panel se
# escala para entrar aca, sea cual sea la resolucion de la camara.
ANCHO_LIENZO = 1280

_MARGEN = 12
_ALTO_BANDA = 78          # banda de veredicto arriba
_ALTO_BARRA = 104         # barra de abajo: una fila de botones y una linea de ayuda

_VERDE = (0, 200, 0)
_ROJO = (0, 0, 235)
_GRIS = (60, 60, 60)
_GRIS_CLARO = (170, 170, 170)
_NEGRO = (0, 0, 0)
_BLANCO = (255, 255, 255)
_AMARILLO = (0, 215, 255)
_FUENTE = cv2.FONT_HERSHEY_SIMPLEX

Rect = tuple[int, int, int, int]  # x1, y1, x2, y2


@dataclass
class DienteEnPantalla:
    """Un diente encontrado en la imagen, con lo que la memoria dijo de EL.

    La caja va en coordenadas de la FOTO, no del panel: el panel escala y centra, y esa
    cuenta la hace la pantalla al dibujar. Asi el que detecta no tiene que saber nada de
    como se muestra.
    """

    caja: tuple[int, int, int, int]
    parecido: Optional[float] = None       # 0..1, la coincidencia de ESE diente
    aprobado: Optional[bool] = None
    concepto: Optional[str] = None
    ejemplo: Optional[np.ndarray] = None   # una foto guardada de ese mismo estado
    elegido: bool = False                  # el que se archiva si se aprieta GUARDAR
    juicio: Optional[Juicio] = None        # lo que dijo la memoria de ESTE diente
    # La foto de modelo que GANO la comparacion, cuando el parecido salio de la galeria
    # entera. No es la que la cabecera nombra: esa es la que eligio el operario con 'm'.
    modelo: Optional[str] = None
    # True cuando el detector NO encontro ningun diente y lo que se esta mirando es el
    # cuadro entero. Hay que decirlo: el numero significa otra cosa en cada caso. Medido
    # sobre las 14 fotos del taller, comparando cada una contra las otras trece, las 10
    # que salieron del cuadro entero dan 81.6%-92.1% y los 4 recortes de diente dan
    # 39.0%-68.6%, siendo todas la misma pieza para el operario: lo que separa esos dos
    # grupos no es el filo, es el encuadre.
    entero: bool = False


@dataclass
class EstadoRevision:
    """Todo lo que la pantalla necesita saber para dibujarse."""

    congelado: bool = False
    veredicto: Optional[Veredicto] = None
    mensaje: Optional[str] = None
    capturas: int = 0
    referencia_faltante: bool = False
    # Nombre del modelo de referencia que se esta mostrando, y cual es de cuantos. Sin esto
    # el operario no sabe contra que esta comparando, que con varios modelos cargados es
    # justamente lo que necesita saber.
    nombre_referencia: Optional[str] = None
    posicion_referencia: tuple[int, int] = (0, 0)
    # Evaluacion en vivo: la nitidez medida del frame actual y si se esta esperando que la
    # imagen se enfoque. Con None se dibuja como siempre (modo a pedido).
    nitidez: Optional[float] = None
    esperando_foco: bool = False
    # Cuantas fotos hay juntadas de cada clase, contando sesiones anteriores. Sin esto el
    # cartel de SIN MODELO es un callejon sin salida: dice que falta el modelo pero no que
    # el operario es justamente quien lo esta construyendo, ni cuanto le falta.
    conteos: Optional[dict] = None
    # Parecido con la foto de modelo, 0..1, medido foto contra foto. Es el veredicto de
    # respaldo mientras no haya modelo entrenado. Ver revision.parecido().
    parecido: Optional[float] = None
    # Lo que dice la MEMORIA: en que concepto cae esta foto segun todas las archivadas.
    # Tiene prioridad sobre el parecido contra una sola foto de modelo, porque compara
    # contra todo lo que el taller junto, no contra la que quedo elegida. Ver memoria.py.
    juicio: Optional["Juicio"] = None
    # Una linea con lo que la memoria sabe hoy: cuantas fotos, de que conceptos, y cuanto
    # acierta sobre ellas. Reemplaza al viejo contador de "12 de 50".
    resumen_memoria: str = ""
    # Los destinos rapidos de la barra: (clave, etiqueta, es_defecto). Vacio = los dos de
    # siempre. Los llena run_live con los conceptos que de verdad existen.
    botones_guardar: list[tuple[str, str, bool]] = field(default_factory=list)
    # En que diente va la orden de afilado abierta. Vacio = no hay ninguna. Es lo que
    # convierte una pila de fotos sueltas en "la sierra 2, diente 14 de 24".
    orden_resumen: str = ""
    # Los dientes encontrados en la imagen, cada uno con lo suyo. Vacio = la pantalla se
    # dibuja como siempre, juzgando la foto entera.
    dientes: list[DienteEnPantalla] = field(default_factory=list)
    # Como viene la sierra de la orden abierta, un cuadrito por diente: "bien", "mal",
    # "duda" o "falta". Vacio = no hay orden y no se dibuja nada.
    barra_dientes: list[str] = field(default_factory=list)
    # Que esta haciendo la captura automatica, para que el operario sepa si tiene que
    # esperar o mover la pieza.
    progreso_automatico: str = ""
    # SI LA SIERRA DE LA ORDEN ABIERTA YA TIENE TODOS LOS DIENTES TOCADOS. Con esto puesto
    # el programa FRENA: deja de anotar y la pantalla cambia el boton grande por VOLVER A
    # LA ORDEN. Sin esto, el operario seguia pasando dientes y el programa los tiraba.
    # Medido replicando el camino del bucle con una sierra de 3 dientes y 6 fotos reales
    # del taller: 3 quedaron anotados, los otros 3 se perdieron sin que nada los anotara
    # --anotar() devuelve None con la sierra completa-- y el .json se reescribio igual las
    # 3 veces. El cartel decia "SIERRA COMPLETA" y desaparecia a los pocos segundos,
    # asi que el que no lo vio paso media sierra contra un programa que no anotaba nada.
    sierra_completa: bool = False
    # SI LA PANTALLA ESTA MOSTRANDO UN VEREDICTO QUE SE PUEDA CRITICAR. Lo pone run_live
    # con la MISMA funcion que arma la critica (_resultado_del_diente), no con una regla
    # parecida escrita aca: si el boton apareciera cuando esa funcion no tiene nada que
    # decir, el operario apretaria CRITICAR y no habria veredicto que contradecir.
    # En blanco --ESPERANDO, ENFOCANDO, SIN MODELO, SIN MEMORIA-- el boton no se dibuja:
    # un boton para discutir con quien no dijo nada no tiene con que llenar la critica.
    se_puede_criticar: bool = False


@dataclass
class Pantalla:
    """La imagen compuesta y donde quedaron los botones."""

    imagen: np.ndarray
    botones: dict[str, Rect] = field(default_factory=dict)

    def boton_en(self, x: int, y: int) -> Optional[str]:
        """Devuelve el nombre del boton que hay en (x, y), o None."""
        for nombre, (x1, y1, x2, y2) in self.botones.items():
            if x1 <= x < x2 and y1 <= y < y2:
                return nombre
        return None


def _encaje(imagen: Optional[np.ndarray], ancho: int, alto: int) -> tuple[float, int, int]:
    """(escala, x0, y0) con que _encajar mete la imagen adentro del recuadro.

    Aparte para poder dibujar ENCIMA en las mismas coordenadas: los recuadros de los
    dientes se calculan sobre la foto original y tienen que caer donde esta esa foto ya
    escalada y centrada. Sin esto, las cajas quedan corridas respecto del diente.
    """
    if imagen is None or imagen.size == 0:
        return 1.0, 0, 0
    alto_img, ancho_img = imagen.shape[:2]
    escala = min(ancho / ancho_img, alto / alto_img)
    nuevo_ancho = max(1, int(ancho_img * escala))
    nuevo_alto = max(1, int(alto_img * escala))
    return escala, (ancho - nuevo_ancho) // 2, (alto - nuevo_alto) // 2


def _encajar(imagen: np.ndarray, ancho: int, alto: int) -> np.ndarray:
    """Escala la imagen para entrar en ancho x alto SIN deformarla, con bandas negras.

    Deformar la imagen del microscopio para llenar el panel haria que el operario compare
    un diente estirado contra una referencia sin estirar. La proporcion se respeta.
    """
    panel = np.zeros((alto, ancho, 3), np.uint8)
    if imagen is None or imagen.size == 0:
        return panel
    if imagen.ndim == 2:
        imagen = cv2.cvtColor(imagen, cv2.COLOR_GRAY2BGR)

    escala, x0, y0 = _encaje(imagen, ancho, alto)
    alto_img, ancho_img = imagen.shape[:2]
    nuevo = (max(1, int(ancho_img * escala)), max(1, int(alto_img * escala)))
    interpolacion = cv2.INTER_AREA if escala < 1.0 else cv2.INTER_LINEAR
    redimensionada = cv2.resize(imagen, nuevo, interpolation=interpolacion)

    panel[y0 : y0 + nuevo[1], x0 : x0 + nuevo[0]] = redimensionada
    return panel


def _titulo_panel(lienzo: np.ndarray, texto: str, x: int, y: int, color) -> None:
    texto_con_fondo(lienzo, texto, (x, y), color, 0.6)


_RELLENO_BOTON = 22       # px de aire a cada lado del texto dentro del boton


def _dibujar_boton(
    lienzo: np.ndarray, x: int, y1: int, y2: int, texto: str, color, escala: float = 0.85
) -> Rect:
    """Dibuja un boton que se ADAPTA a su texto y devuelve el rectangulo que ocupo.

    El ancho sale de medir el texto, no de un numero fijo: con anchos fijos, cambiar
    "APROBADA" por "GUARDAR APROBADA" hacia que las letras se salieran de la caja y se
    montaran sobre el boton de al lado, que es exactamente lo que no puede pasar en un
    boton que decide si una sierra se tira o no.
    """
    ancho_texto, alto_texto, grosor = _tamano_texto(texto, escala)
    x2 = x + ancho_texto + 2 * _RELLENO_BOTON
    cv2.rectangle(lienzo, (x, y1), (x2, y2), color, cv2.FILLED)
    cv2.rectangle(lienzo, (x, y1), (x2, y2), _BLANCO, 2)
    cy = y1 + (y2 - y1 + alto_texto) // 2 - 6
    cv2.putText(
        lienzo,
        texto,
        (x + _RELLENO_BOTON, cy),
        _FUENTE,
        escala,
        _color_texto(color),
        grosor,
        cv2.LINE_AA,
    )
    return (x, y1, x2, y2)


def _banda_veredicto(lienzo: np.ndarray, estado: EstadoRevision, cfg: AppConfig) -> None:
    ancho = lienzo.shape[1]
    if not estado.congelado:
        cv2.rectangle(lienzo, (0, 0), (ancho, _ALTO_BANDA), _GRIS, cv2.FILLED)
        cv2.putText(
            lienzo,
            "ACOMODE LA PIEZA Y APRIETE REVISAR",
            (16, 50),
            _FUENTE,
            0.9,
            _GRIS_CLARO,
            2,
            cv2.LINE_AA,
        )
        return

    veredicto = estado.veredicto
    if veredicto is None:
        cv2.rectangle(lienzo, (0, 0), (ancho, _ALTO_BANDA), _AMARILLO, cv2.FILLED)
        cv2.putText(
            lienzo,
            "SIN MODELO - no hay veredicto todavia",
            (16, 52),
            _FUENTE,
            0.9,
            _NEGRO,
            2,
            cv2.LINE_AA,
        )
        return

    es_defecto = veredicto.clase in cfg.clases_defecto
    color = _ROJO if es_defecto else _VERDE
    cv2.rectangle(lienzo, (0, 0), (ancho, _ALTO_BANDA), color, cv2.FILLED)
    titulo = f"{veredicto.clase.upper()}   {veredicto.confianza * 100:.0f}%"
    cv2.putText(lienzo, titulo, (16, 56), _FUENTE, 1.3, _color_texto(color), 3, cv2.LINE_AA)

    if veredicto.probabilidades:
        partes = [
            f"{nombre}: {valor * 100:.0f}%"
            for nombre, valor in sorted(
                veredicto.probabilidades.items(), key=lambda kv: kv[1], reverse=True
            )
        ]
        detalle = "   |   ".join(partes)
        ancho_detalle, _, _ = _tamano_texto(detalle, 0.6)
        cv2.putText(
            lienzo,
            detalle,
            (max(16, ancho - ancho_detalle - 16), 50),
            _FUENTE,
            0.6,
            _color_texto(color),
            2,
            cv2.LINE_AA,
        )


def componer(
    vivo: np.ndarray,
    referencia: Optional[np.ndarray],
    cfg: AppConfig,
    estado: EstadoRevision,
) -> Pantalla:
    """Arma la pantalla de revision. No modifica ninguna de las imagenes que recibe."""
    ancho_panel = (ANCHO_LIENZO - 3 * _MARGEN) // 2
    alto_img, ancho_img = vivo.shape[:2]
    alto_panel = max(240, int(ancho_panel * alto_img / max(1, ancho_img)))

    alto_total = _ALTO_BANDA + alto_panel + 2 * _MARGEN + _ALTO_BARRA
    lienzo = np.full((alto_total, ANCHO_LIENZO, 3), 28, np.uint8)

    y_panel = _ALTO_BANDA + _MARGEN
    x_izq, x_der = _MARGEN, 2 * _MARGEN + ancho_panel

    lienzo[y_panel : y_panel + alto_panel, x_izq : x_izq + ancho_panel] = _encajar(
        vivo, ancho_panel, alto_panel
    )

    if referencia is not None:
        lienzo[y_panel : y_panel + alto_panel, x_der : x_der + ancho_panel] = _encajar(
            referencia, ancho_panel, alto_panel
        )
    else:
        # Sin referencia se explica que falta y como conseguirla, en vez de un hueco negro
        # que parece un error del programa.
        cv2.rectangle(
            lienzo,
            (x_der, y_panel),
            (x_der + ancho_panel, y_panel + alto_panel),
            (45, 45, 45),
            cv2.FILLED,
        )
        for indice, linea in enumerate(
            (
                "Falta la foto de referencia.",
                "",
                "Pone una pieza APROBADA bajo el",
                "microscopio y apreta la tecla  f",
                "para guardarla como referencia.",
            )
        ):
            if not linea:
                continue
            cv2.putText(
                lienzo,
                linea,
                (x_der + 24, y_panel + 70 + indice * 34),
                _FUENTE,
                0.62,
                _GRIS_CLARO,
                1,
                cv2.LINE_AA,
            )

    _banda_veredicto(lienzo, estado, cfg)

    etiqueta_izq = "PIEZA CONGELADA" if estado.congelado else "EN VIVO"
    _titulo_panel(lienzo, etiqueta_izq, x_izq + 6, y_panel + 6, _NEGRO)
    _titulo_panel(lienzo, "REFERENCIA APROBADA", x_der + 6, y_panel + 6, _NEGRO)

    # --- barra de botones ---
    y_barra = y_panel + alto_panel + _MARGEN
    cv2.rectangle(lienzo, (0, y_barra), (ANCHO_LIENZO, alto_total), (18, 18, 18), cv2.FILLED)

    alto_boton = 52
    y1 = y_barra + 8
    y2 = y1 + alto_boton
    botones: dict[str, Rect] = {}

    if estado.congelado:
        botones["seguir"] = _dibujar_boton(lienzo, _MARGEN, y1, y2, "OTRA PIEZA", _GRIS)
        x = botones["seguir"][2] + _MARGEN
        # LOS DOS BOTONES DE GUARDAR SIGUEN A LOS CONCEPTOS QUE HAY, igual que en la
        # pantalla simple. Antes estaban clavados en "aprobada" y "rechazada": el bucle
        # archiva con `elif accion in cfg.clases` (run_live), asi que con los conceptos de
        # verdad del taller --Sierra_Afilada, Dientes_rotos, Diente_sin_placa,
        # Sierra_Nueva_TP-- esas dos claves no son ningun concepto y los botones NO HACIAN
        # NADA: se apretaban, no pasaba nada y la pantalla no decia por que. Un boton que
        # no hace lo que dice es lo mismo que prometer un veredicto que no se va a dar.
        # La tecla 'a' y la 'r' nunca tuvieron el problema: salen de _destinos_rapidos(),
        # que es lo mismo que llega aca en botones_guardar.
        destinos = estado.botones_guardar or [
            ("aprobada", "GUARDAR APROBADA", False),
            ("rechazada", "GUARDAR RECHAZADA", True),
        ]
        for clave, etiqueta, es_defecto in destinos[:2]:
            botones[clave] = _dibujar_boton(
                lienzo, x, y1, y2, etiqueta, _ROJO if es_defecto else _VERDE
            )
            x = botones[clave][2] + _MARGEN
    else:
        botones["revisar"] = _dibujar_boton(
            lienzo, _MARGEN, y1, y2, "REVISAR", (150, 90, 0), 1.0
        )

    ancho_salir, _, _ = _tamano_texto("SALIR", 0.85)
    botones["salir"] = _dibujar_boton(
        lienzo,
        ANCHO_LIENZO - _MARGEN - ancho_salir - 2 * _RELLENO_BOTON,
        y1,
        y2,
        "SALIR",
        (40, 40, 120),
    )

    # La ayuda va en su PROPIO renglon, debajo de los botones. Antes compartia la franja y
    # se montaba encima de ellos.
    ayuda = "espacio o clic = REVISAR   |   a aprobada   |   r rechazada   |   f fijar referencia   |   q salir"
    if estado.capturas:
        ayuda += f"   |   guardadas: {estado.capturas}"
    cv2.putText(
        lienzo,
        ayuda,
        (_MARGEN, y2 + 24),
        _FUENTE,
        0.46,
        _GRIS_CLARO,
        1,
        cv2.LINE_AA,
    )

    if estado.mensaje:
        ancho_msg, alto_msg, _ = _tamano_texto(estado.mensaje, 0.8)
        texto_con_fondo(
            lienzo,
            estado.mensaje,
            ((ANCHO_LIENZO - ancho_msg) // 2, y_panel + alto_panel - alto_msg - 14),
            _VERDE,
            0.8,
        )

    return Pantalla(imagen=lienzo, botones=botones)


# ---------------------------------------------------------------------------
# MODO SIMPLE: dos recuadros y un cartel RESULTADO enorme abajo.
#
# Pensado para que lo lea cualquiera, de un vistazo y desde lejos: sin
# porcentajes por clase, sin nombres de modelo, sin jerga. Dos palabras.
# ---------------------------------------------------------------------------



_LADO_PARECIDO = 256
_MARGEN_PARECIDO = 5  # 1/5 de recorte por lado al armar la plantilla


def _para_comparar(imagen: np.ndarray) -> np.ndarray:
    """Lleva una foto a gris, a un tamano fijo y SIN brillo ni contraste propios.

    La normalizacion es lo que hace viable comparar fotos del microscopio. Medido sobre
    tres fotos del mismo diente guardadas con exposiciones distintas --01-LU3F-0300,
    02-R01 y 03-FREUD-250, que difieren en el 100% de los pixeles, con una diferencia
    media de 19 a 39 niveles-- el parecido da 1.000: la luz desaparece por completo.
    Sin normalizar, esa misma terna se veria como tres piezas diferentes.
    """
    if imagen.ndim == 3:
        imagen = cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)
    chica = cv2.resize(
        imagen, (_LADO_PARECIDO, _LADO_PARECIDO), interpolation=cv2.INTER_AREA
    ).astype(np.float32)
    return (chica - chica.mean()) / (chica.std() + 1e-6)


def parecido(imagen: Optional[np.ndarray], referencia: Optional[np.ndarray]) -> Optional[float]:
    """Cuanto se parece la foto de la pieza a la foto de modelo, entre 0 y 1.

    ESTO SI ES una comparacion foto contra foto, y es lo que el operario siempre creyo que
    mostraba la pantalla. Sirve cuando todavia no hay modelo entrenado: el numero sale de
    las dos imagenes que estan a la vista, no de un modelo que puede estar mirando otra
    cosa.

    COMO ESTA HECHA, Y POR QUE ASI:

      - En GRIS y normalizada, para que no la gobierne la luz del microscopio, que cambia
        entre foto y foto (ver _para_comparar).
      - Con matchTemplate en vez de restar pixel a pixel, porque la pieza se apoya a mano y
        nunca cae en el mismo lugar. Se recorta el centro del modelo y se lo busca sobre la
        pieza, quedandose con el mejor calce. Sin esto, correr la pieza unos milimetros
        derrumba el numero aunque sea el mismo diente.

    LO QUE ESTE NUMERO NO ES: un veredicto de afilado. Mide parecido visual con UNA foto.
    Medido sobre las fotos del taller del 12/11, la pieza marcada como buena y la marcada
    como mala dieron las dos 94.8% --porque resultaron ser el mismo archivo-- asi que
    mientras no haya fotos de dientes gastados de verdad, este numero no puede distinguir
    un filo sano de uno redondeado. Para eso hace falta el modelo entrenado.
    """
    if imagen is None or referencia is None:
        return None
    try:
        a = _para_comparar(imagen)
        b = _para_comparar(referencia)
    except cv2.error:
        return None
    m = _LADO_PARECIDO // _MARGEN_PARECIDO
    plantilla = b[m:-m, m:-m]
    if plantilla.size == 0:
        return None
    mejor = float(cv2.matchTemplate(a, plantilla, cv2.TM_CCOEFF_NORMED).max())
    return float(max(0.0, min(1.0, mejor)))


def coincidencia(veredicto: Optional[Veredicto], cfg: AppConfig) -> Optional[float]:
    """Cuanto se parece la pieza a una APROBADA, entre 0 y 1. None si no hay veredicto.

    QUE ES: la probabilidad que el modelo le da al conjunto de clases sanas. Como se lo
    entreno con fotos de piezas aprobadas y rechazadas, ese numero se lee como "cuanto se
    parece esto a las piezas buenas".

    QUE NO ES: una comparacion pixel a pixel contra la foto de referencia. Esa comparacion
    estaria dominada por la luz y el encuadre, no por el estado del filo --dos fotos del
    mismo diente con distinta iluminacion dan muy distinto, y dos dientes distintos con la
    misma luz dan casi igual--, y devolveria un porcentaje con cara de dato que no mide
    nada. La foto de referencia esta para que la compare el ojo del operario.

    Se suman TODAS las clases sanas, no solo la primera, para que siga andando si algun dia
    el esquema pasa de aprobada/rechazada a varios defectos con nombre propio.
    """
    if veredicto is None:
        return None
    sanas = [c for c in cfg.clases if c not in cfg.clases_defecto]
    if not sanas:
        return None
    if veredicto.probabilidades:
        return float(sum(veredicto.probabilidades.get(clase, 0.0) for clase in sanas))
    # Un veredicto sin desglose igual dice algo: si la clase que gano es sana, la confianza
    # ES la coincidencia; si gano una de defecto, lo que queda para las sanas es el resto.
    if veredicto.clase in sanas:
        return float(veredicto.confianza)
    return float(1.0 - veredicto.confianza)


def _cartel_resultado(
    lienzo: np.ndarray,
    y: int,
    estado: EstadoRevision,
    cfg: AppConfig,
) -> None:
    """Dibuja la franja RESULTADO y, adentro, APROBADO o DESAPROBADO."""
    alto_total = lienzo.shape[0]
    ancho = lienzo.shape[1]

    texto_con_fondo(lienzo, "RESULTADO", (_MARGEN, y), _NEGRO, 0.7)
    y_caja = y + 34
    caja = (_MARGEN, y_caja, ancho - _MARGEN, min(alto_total - 4, y_caja + _ALTO_RESULTADO))

    valor = coincidencia(estado.veredicto, cfg) if estado.congelado else None

    if not estado.congelado:
        color, titulo, detalle = (55, 55, 55), "ESPERANDO", "apriete REVISAR"
    elif valor is None:
        color, titulo = (0, 170, 220), "SIN MODELO"
        detalle = "no hay modelo entrenado todavia"
    elif valor >= float(cfg.interfaz.umbral_aprobacion):
        color, titulo = _VERDE, "APROBADO"
        detalle = f"coincidencia {valor * 100:.0f}%  (minimo {cfg.interfaz.umbral_aprobacion * 100:.0f}%)"
    else:
        color, titulo = _ROJO, "DESAPROBADO"
        detalle = f"coincidencia {valor * 100:.0f}%  (minimo {cfg.interfaz.umbral_aprobacion * 100:.0f}%)"

    cv2.rectangle(lienzo, (caja[0], caja[1]), (caja[2], caja[3]), color, cv2.FILLED)
    cv2.rectangle(lienzo, (caja[0], caja[1]), (caja[2], caja[3]), _BLANCO, 3)

    escala_titulo = 2.6
    ancho_t, alto_t, grosor_t = _tamano_texto(titulo, escala_titulo)
    # Si la palabra no entra a lo ancho, se achica hasta que entre: "DESAPROBADO" es larga
    # y el lienzo depende de la camara. Un cartel cortado por el borde no se puede leer.
    while ancho_t > (caja[2] - caja[0]) - 40 and escala_titulo > 0.8:
        escala_titulo -= 0.1
        ancho_t, alto_t, grosor_t = _tamano_texto(titulo, escala_titulo)

    cx = caja[0] + ((caja[2] - caja[0]) - ancho_t) // 2 + 3
    cy = caja[1] + ((caja[3] - caja[1]) + alto_t) // 2 - 22
    cv2.putText(
        lienzo, titulo, (cx, cy), _FUENTE, escala_titulo, _color_texto(color), grosor_t + 1,
        cv2.LINE_AA,
    )
    ancho_d, _, _ = _tamano_texto(detalle, 0.66)
    cv2.putText(
        lienzo,
        detalle,
        (caja[0] + ((caja[2] - caja[0]) - ancho_d) // 2 + 3, caja[3] - 18),
        _FUENTE,
        0.66,
        _color_texto(color),
        2,
        cv2.LINE_AA,
    )


# Todo lo que ocupa el lienzo ADEMAS de los recuadros de imagen: titulos, la palabra
# RESULTADO, el cartel y la fila de botones. Se usa para despejar cuanto alto le queda a los
# recuadros cuando hay que entrar en una pantalla chica.
# Medidas de la pantalla simple. Estan juntas aca porque el alto total depende de ellas:
# cuando el lienzo no entra en el monitor, lo que se achica es el RECUADRO de imagen y
# estas franjas se respetan enteras.
_ALTO_CABECERA = 46       # la fila con SIERRA / MODELO APROBADO
_ALTO_RESULTADO = 136     # la tarjeta del veredicto
_ALTO_BOTONES = 76        # la fila de botones
_MARGEN_SIMPLE = 18

_ALTO_FIJO_SIMPLE = (
    _ALTO_CABECERA + 3 * _MARGEN_SIMPLE + _ALTO_RESULTADO + _ALTO_BOTONES
)

# EL CARTEL VERDE DEL TALLER: con que cuerpo se escribe y cuanto aire lleva a los costados.
# Estaban sueltos adentro de componer_simple, y ahora los necesita tambien
# cartel_que_entra(), que es quien decide si un cartel se va a poder leer: los dos tienen
# que mirar el mismo numero o uno arma carteles que el otro corta.
_CUERPO_CARTEL = 22
_AIRE_CARTEL = 18
# El cartel va CENTRADO, asi que lo que no entra se corta por los DOS lados. Lo que entra
# es el ancho del lienzo menos el aire del recuadro.
_TOPE_CARTEL = ANCHO_LIENZO - 2 * _AIRE_CARTEL


def cartel_que_entra(partes) -> str:
    """Junta las partes del cartel con " - " y suelta las de ATRAS que no entren.

    POR QUE HACE FALTA: el numero de orden lo teclea el operario --el formulario le deja
    escribir 40 letras-- y el nombre del informe sale de ese numero, asi que un cartel que
    nombra el archivo puede no entrar. Medido con tipografia.medir en cuerpo 22 negrita,
    sobre el cartel de la sierra terminada, contra los 1244 px que entran:

        numero de  7 letras (el del taller)   SIERRA n COMPLETA ......  844 px   entra
                                              ORDEN COMPLETA .........  801 px   entra
        numero de 39 letras                   SIERRA n COMPLETA ...... 1210 px   entra
        numero de 40 letras                   SIERRA n COMPLETA ...... 1633 px   NO entra
                                              ORDEN COMPLETA ......... 1590 px   NO entra

    (las tres partes puestas: la cabeza, SIN FOTO DE PRUEBA y el nombre del informe)

    Lo que no entra, CENTRADO, se corta por los dos lados: no se lee NADA, ni la parte que
    si entraba. Por eso las partes van en orden de importancia y lo que se suelta es lo de
    atras: que la sierra termino y que falta la foto de prueba son cosas que el operario
    tiene que hacer, y donde quedo el informe esta en el registro y en la pantalla de la
    orden.

    LA PRIMERA NO SE SUELTA NUNCA, ni aunque sola no entre: un cartel cortado todavia se
    lee a medias, y uno vacio deja la pantalla sin decir nada. El que arma el cartel pone
    adelante lo que el operario tiene que saber.

    Las partes vacias se saltean, asi que el llamador puede pasar "" y no armar la lista a
    mano.
    """
    utiles = [str(parte).strip() for parte in partes if str(parte).strip()]
    if not utiles:
        return ""
    while len(utiles) > 1:
        texto = " - ".join(utiles)
        if tipografia.medir(texto, _CUERPO_CARTEL, negrita=True)[0] <= _TOPE_CARTEL:
            return texto
        utiles.pop()
    return utiles[0]

# Por debajo de esto los recuadros no muestran nada util: antes que seguir achicandolos
# --o peor, achicar el cartel de resultado y los botones, que es lo que hay que leer y
# apretar-- la pantalla se queda en este piso aunque el monitor sea mas chico.
_ALTO_MINIMO_PANEL = 180

# Alto minimo del lienzo del modo simple. Es el piso real: pedirle menos no lo achica mas.
ALTO_MINIMO_LIENZO = _ALTO_FIJO_SIMPLE + _ALTO_MINIMO_PANEL


# ---------------------------------------------------------------------------
# PALETA Y PRIMITIVAS DEL REDISENO
# ---------------------------------------------------------------------------

# Todo en BGR, que es como los quiere OpenCV.
_FONDO = (26, 21, 17)            # azul petroleo muy oscuro, no negro puro
_SUPERFICIE = (40, 33, 28)       # las tarjetas, apenas mas claras que el fondo
_BORDE = (62, 52, 44)            # borde sutil, para separar sin gritar
_TEXTO = (240, 238, 232)
_TEXTO_TENUE = (168, 155, 139)
_VERDE_OK = (88, 170, 70)        # verde contenido: se lee de lejos sin vibrar
_ROJO_NO = (60, 50, 220)
_AMBAR = (20, 160, 235)
_AZUL = (200, 130, 40)
_FUENTE_TITULO = cv2.FONT_HERSHEY_DUPLEX   # doble trazo: menos "dibujo tecnico"


def _rect_redondeado(
    img: np.ndarray,
    pt1: tuple[int, int],
    pt2: tuple[int, int],
    color,
    radio: int = 12,
    grosor: int = -1,
) -> None:
    """Rectangulo con esquinas redondeadas. OpenCV no trae uno."""
    x1, y1 = pt1
    x2, y2 = pt2
    radio = max(0, min(radio, (x2 - x1) // 2, (y2 - y1) // 2))
    if radio == 0:
        cv2.rectangle(img, pt1, pt2, color, grosor, cv2.LINE_AA)
        return
    if grosor < 0:
        cv2.rectangle(img, (x1 + radio, y1), (x2 - radio, y2), color, -1, cv2.LINE_AA)
        cv2.rectangle(img, (x1, y1 + radio), (x2, y2 - radio), color, -1, cv2.LINE_AA)
    else:
        cv2.line(img, (x1 + radio, y1), (x2 - radio, y1), color, grosor, cv2.LINE_AA)
        cv2.line(img, (x1 + radio, y2), (x2 - radio, y2), color, grosor, cv2.LINE_AA)
        cv2.line(img, (x1, y1 + radio), (x1, y2 - radio), color, grosor, cv2.LINE_AA)
        cv2.line(img, (x2, y1 + radio), (x2, y2 - radio), color, grosor, cv2.LINE_AA)
    for cx, cy, a1, a2 in (
        (x1 + radio, y1 + radio, 180, 270),
        (x2 - radio, y1 + radio, 270, 360),
        (x1 + radio, y2 - radio, 90, 180),
        (x2 - radio, y2 - radio, 0, 90),
    ):
        cv2.ellipse(img, (cx, cy), (radio, radio), 0, a1, a2, color, grosor, cv2.LINE_AA)


def _tarjeta(img: np.ndarray, pt1, pt2, relleno=_SUPERFICIE, radio: int = 14) -> None:
    """Una superficie elevada: relleno mas claro que el fondo, con borde sutil."""
    _rect_redondeado(img, pt1, pt2, relleno, radio, -1)
    _rect_redondeado(img, pt1, pt2, _BORDE, radio, 1)


def _icono_veredicto(img: np.ndarray, centro, radio: int, aprobado: Optional[bool], color) -> None:
    """Tilde, cruz o reloj segun el veredicto.

    La forma importa tanto como el color: a tres metros se reconoce antes que la palabra,
    y para alguien que no distingue bien rojo de verde es la unica senal que queda.
    """
    cx, cy = centro
    cv2.circle(img, (cx, cy), radio, color, -1, cv2.LINE_AA)
    cv2.circle(img, (cx, cy), radio, _TEXTO, 2, cv2.LINE_AA)
    grosor = max(3, radio // 6)
    if aprobado is True:
        cv2.line(img, (cx - radio // 2, cy), (cx - radio // 8, cy + radio // 2),
                 _TEXTO, grosor, cv2.LINE_AA)
        cv2.line(img, (cx - radio // 8, cy + radio // 2), (cx + radio // 2, cy - radio // 2),
                 _TEXTO, grosor, cv2.LINE_AA)
    elif aprobado is False:
        d = radio // 2
        cv2.line(img, (cx - d, cy - d), (cx + d, cy + d), _TEXTO, grosor, cv2.LINE_AA)
        cv2.line(img, (cx + d, cy - d), (cx - d, cy + d), _TEXTO, grosor, cv2.LINE_AA)
    else:
        cv2.line(img, (cx, cy - radio // 2), (cx, cy), _TEXTO, grosor, cv2.LINE_AA)
        cv2.line(img, (cx, cy), (cx + radio // 3, cy + radio // 3), _TEXTO, grosor, cv2.LINE_AA)


def _barra_coincidencia(
    img: np.ndarray, x1: int, y: int, x2: int, valor: float, umbral: float, color
) -> None:
    """Barra de coincidencia con una marca en el umbral.

    Dice algo que el porcentaje suelto no decia: si paso raspando o de sobra.
    """
    alto = 14
    _rect_redondeado(img, (x1, y), (x2, y + alto), _FONDO, alto // 2, -1)
    ancho = x2 - x1
    lleno = int(ancho * max(0.0, min(1.0, valor)))
    if lleno > alto:
        _rect_redondeado(img, (x1, y), (x1 + lleno, y + alto), color, alto // 2, -1)
    marca = x1 + int(ancho * max(0.0, min(1.0, umbral)))
    cv2.line(img, (marca, y - 5), (marca, y + alto + 5), _TEXTO, 2, cv2.LINE_AA)


def nitidez(frame: np.ndarray) -> float:
    """Cuan enfocada esta la imagen: varianza del laplaciano.

    Es la medida clasica de foco y aca separa muy bien. Medido sobre una foto real del
    microscopio:

        enfocada                        94.6
        con un desenfoque de 3x3         7.1    (trece veces menos)
        movida 3 px                     24.7
        movida 7 px                     11.5

    Sirve para no opinar sobre una imagen que no da para opinar. El valor absoluto depende
    de la camara y de lo que se este mirando, por eso el umbral es configurable y la
    pantalla muestra el numero medido cuando no alcanza: asi se ajusta mirando, no a ciegas.
    """
    gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    return float(cv2.Laplacian(gris, cv2.CV_64F).var())


def estado_resultado(
    estado: EstadoRevision, cfg: AppConfig
) -> tuple[str, str, tuple, Optional[bool]]:
    """(titulo, detalle, color, aprobado) del cartel de resultado.

    Aparte para poder probar la DECISION sin tener que leer pixeles de una imagen.
    """
    if estado.esperando_foco:
        detalle = "acerque o enfoque la pieza"
        if estado.nitidez is not None:
            detalle = (
                f"nitidez {estado.nitidez:.0f}, hace falta "
                f"{cfg.interfaz.nitidez_minima:.0f}"
            )
        return "ENFOCANDO", detalle, _AMBAR, None
    if not estado.congelado and estado.veredicto is None and estado.nitidez is None:
        return "ESPERANDO", "apriete REVISAR", _SUPERFICIE, None
    # De donde sale el numero se DICE en pantalla, siempre. Mostrar un porcentaje sin
    # decir que lo produjo fue el error que hizo aparecer un DESAPROBADO 36% con las dos
    # imagenes practicamente iguales: el numero venia de un modelo entrenado con otra cosa
    # y nadie podia saberlo mirando la pantalla.
    # Con VARIOS dientes a la vista no hay un veredicto: hay uno por diente, y cada uno
    # esta escrito sobre su recuadro. El cartel pasa a ser el resumen, porque un unico
    # APROBADO enorme sobre una foto con un diente bueno y uno roto seria mentira.
    if len(estado.dientes) > 1:
        return _resultado_de_varios(estado)
    # CON UN SOLO DIENTE, EL CARTEL ES EL DEL RECUADRO. No se vuelve a decidir aca: el
    # cartel toma el veredicto que ya tiene ese diente. Mientras lo recalculaba a partir
    # del porcentaje suelto, los dos podian decir cosas opuestas sobre la misma pieza,
    # porque el recuadro ademas mira EN QUE concepto cayo. Medido con las fotos del taller:
    # un diente cuya foto archivada mas parecida era 'mal_afilado' al 84% salia con el
    # recuadro ROJO y el cartel diciendo APROBADO 84%, los dos al mismo tiempo.
    if len(estado.dientes) == 1:
        cartel = _resultado_de_un_diente(estado.dientes[0], cfg)
        if cartel is not None:
            return cartel

    valor = coincidencia(estado.veredicto, cfg)
    origen = "segun el modelo entrenado"
    umbral = float(cfg.interfaz.umbral_aprobacion)
    # Sin modelo entrenado manda la MEMORIA, que compara contra TODAS las fotos archivadas,
    # y recien despues el parecido contra la unica foto de modelo que este elegida. El
    # orden no es un detalle: una foto suelta puede no ser representativa de nada, y
    # treinta fotos archivadas por el taller si lo son.
    if valor is None and estado.juicio is not None:
        return _resultado_de_memoria(estado.juicio, cfg)
    if valor is None and estado.parecido is not None:
        if not getattr(cfg.interfaz, "veredicto_por_parecido", False):
            # Se MUESTRA el parecido, pero no se lo disfraza de veredicto. Medido sobre las
            # fotos del taller, dos tomas de la misma pieza dan 78% y dos de piezas
            # distintas 79%: el numero no separa. Lo unico que distingue con confianza es
            # "es exactamente la misma toma" (100%). Pintar verde o rojo con esto seria el
            # mismo error que el DESAPROBADO 36%.
            return (
                f"PARECIDO {estado.parecido * 100:.0f}%",
                "con la foto de modelo - todavia no es un veredicto de afilado",
                _AMBAR,
                None,
            )
        valor, origen = estado.parecido, "comparando con la foto de modelo"
        # Otra escala, otro umbral. Con el del modelo (0.70), dos piezas DISTINTAS daban
        # APROBADO: medido, dos dientes diferentes de este microscopio rondan 60-71%.
        umbral = float(getattr(cfg.interfaz, "umbral_parecido", umbral))
    if valor is None:
        return "SIN MODELO", _progreso_del_dataset(estado, cfg), _AMBAR, None
    detalle = f"{valor * 100:.0f}% - {origen}"
    if valor >= umbral:
        return "APROBADO", detalle, _VERDE_OK, True
    return "DESAPROBADO", detalle, _ROJO_NO, False


# LOS CARTELES CON LOS QUE LA PANTALLA NO ESTA DICIENDO EN QUE QUEDO LA PIEZA. Son los
# estados de "todavia no" --ESPERANDO, ENFOCANDO-- y los tres en los que el programa dice
# con todas las letras que no puede opinar: no hay modelo, no hay fotos guardadas, o las
# hay pero no alcanzan o quedaron parejas. Estan juntos aca porque hay una pregunta que se
# hace desde afuera --si hay veredicto que criticar-- y la respuesta tiene que salir de las
# mismas palabras que la pantalla esta mostrando, no de una regla parecida escrita en otro
# modulo que se desincronice en el primer cartel nuevo.
_CARTELES_SIN_VEREDICTO = frozenset({
    "ESPERANDO", "ENFOCANDO", "SIN MODELO", "SIN MEMORIA", "NO ESTOY SEGURO",
    "FALTAN FOTOS",
})


def cartel_del_veredicto(estado: EstadoRevision, cfg: AppConfig) -> Optional[str]:
    """La palabra grande de la pantalla, SI es un veredicto. None si no lo es.

    None quiere decir que la pantalla no esta diciendo en que quedo la pieza, y entonces no
    hay nada que contradecir: eso es lo que decide que el boton CRITICAR no este.

    ESTA PREGUNTA NO SE PUEDE CONTESTAR MIRANDO SOLO LOS DIENTES. El cartel se decide por
    orden de prioridad --primero el foco, despues "esperando", recien ahi los dientes-- asi
    que un diente con veredicto adentro de estado.dientes no significa que la pantalla lo
    este mostrando. Medido dibujando la pantalla en vivo con un diente ya juzgado
    (Dientes_rotos al 76%) y la nitidez sin medir: el cartel decia ESPERANDO - apriete
    REVISAR, y el boton de criticar estaba igual. La critica habria quedado anotada contra
    un veredicto que el operario no vio en ninguna parte.
    """
    titulo, _detalle, _color, _aprobado = estado_resultado(estado, cfg)
    return None if titulo in _CARTELES_SIN_VEREDICTO else titulo


def _resultado_de_un_diente(
    diente: "DienteEnPantalla", cfg: AppConfig
) -> Optional[tuple[str, str, tuple, Optional[bool]]]:
    """El cartel de un solo diente, sacado del MISMO veredicto que pinta su recuadro.

    Devuelve None cuando ese diente no opina nada: ahi sigue el camino de siempre, que es
    el que sabe decir "SIN MODELO", "PARECIDO x%" o cuanto falta para que la memoria pueda
    juzgar.
    """
    if diente.juicio is not None:
        return _resultado_de_memoria(diente.juicio, cfg)
    if diente.aprobado is None:
        # SIN VEREDICTO TAMBIEN HAY QUE DECIR DE DONDE SALIO EL NUMERO. Con
        # veredicto_por_parecido en false este diente no trae aprobado, y el camino de
        # abajo mostraba "PARECIDO xx% - con la foto de modelo" aunque ese xx% lo hubiera
        # medido la memoria contra las fotos ARCHIVADAS: la pantalla nombraba una foto que
        # nadie miro. Medido con el taller de hoy --14 fotos en 'afilado'-- y la llave en
        # false: 70%, 87% y 89% salidos de memoria.mejor_parecido(), los tres rotulados
        # "con la foto de modelo".
        if diente.concepto and diente.parecido is not None:
            return (
                f"PARECIDO {diente.parecido * 100:.0f}%",
                f"con {diente.concepto}, la foto archivada mas parecida - todavia no es "
                "un veredicto de afilado",
                _AMBAR,
                None,
            )
        return None
    porcentaje = "" if diente.parecido is None else f"{diente.parecido * 100:.0f}% - "
    if diente.concepto:
        detalle = f"{porcentaje}se parece a {diente.concepto}, la foto archivada mas parecida"
    elif diente.modelo:
        # CUAL de las fotos de modelo dio ese numero. El porcentaje es el MEJOR de toda la
        # galeria y la cabecera nombra la que eligio el operario con 'm': medido sobre una
        # foto del taller contra los tres modelos reales, el maximo (80%) salia de
        # modelo_20261112_161523 y contra la nombrada arriba daba 62%, con el veredicto al
        # reves. Decir "las fotos de modelo" no alcanzaba: el operario no tenia como saber
        # contra cual se midio, y apretando 'm' el numero no se movia.
        detalle = f"{porcentaje}la que mas se parece de las fotos de modelo: {diente.modelo}"
    else:
        detalle = f"{porcentaje}comparando con las fotos de modelo"
    if diente.aprobado:
        return "APROBADO", detalle, _VERDE_OK, True
    return "DESAPROBADO", detalle, _ROJO_NO, False


def _resultado_de_varios(estado: EstadoRevision) -> tuple[str, str, tuple, Optional[bool]]:
    """El cartel cuando hay mas de un diente en la imagen: el resumen de los recuadros."""
    buenos = sum(1 for d in estado.dientes if d.aprobado is True)
    malos = sum(1 for d in estado.dientes if d.aprobado is False)
    dudosos = len(estado.dientes) - buenos - malos

    partes = []
    if buenos:
        partes.append(f"{buenos} bien")
    if malos:
        partes.append(f"{malos} para rechazar")
    if dudosos:
        partes.append(f"{dudosos} sin decidir")
    detalle = ", ".join(partes) + "  -  el porcentaje de cada uno esta sobre su recuadro"

    if malos:
        color, aprobado = _ROJO_NO, False
    elif dudosos:
        color, aprobado = _AMBAR, None
    else:
        color, aprobado = _VERDE_OK, True
    return f"{len(estado.dientes)} DIENTES", detalle, color, aprobado


def _resultado_de_memoria(juicio: Juicio, cfg: AppConfig) -> tuple[str, str, tuple, Optional[bool]]:
    """El cartel cuando quien opina es la memoria de fotos archivadas.

    NO SE FUERZA UN VEREDICTO. Cuando la memoria no se anima --porque los dos conceptos
    quedaron parejos, o porque la foto no se parece a nada de lo guardado-- la pantalla lo
    dice con el motivo. Un "APROBADO" salido de un empate es peor que no decir nada: el
    operario no tiene como saber que fue un empate.
    """
    if not juicio.decidio:
        # TRES CARTELES DISTINTOS PORQUE SON TRES COSAS DISTINTAS, y lo que el operario
        # tiene que hacer con cada una es distinto:
        #   SIN MEMORIA   -> no hay fotos guardadas: hay que empezar a archivar
        #   FALTAN FOTOS  -> la memoria reconoce lo que ve pero ese concepto no llego al
        #                    minimo de fotos: hay que sacarle una mas a ESE concepto
        #   NO ESTOY SEGURO -> reconoce dos cosas parejas y no se anima
        # Antes las dos ultimas salian igual, con el cartel de la duda, y el operario no
        # tenia como saber que alcanzaba con archivar una foto para destrabarlo.
        if not juicio.vecinos:
            titulo = "SIN MEMORIA"
        elif juicio.falta_fotos:
            titulo = "FALTAN FOTOS"
        else:
            titulo = "NO ESTOY SEGURO"
        return titulo, juicio.motivo or "la memoria no tiene con que comparar", _AMBAR, None

    nombre = str(juicio.concepto)
    detalle = (
        f"se parece a {nombre} ({juicio.parecido * 100:.0f}%) - "
        f"entre las {juicio.fotos_en_memoria} fotos guardadas"
    )
    if nombre in cfg.clases_defecto:
        return "DESAPROBADO", detalle, _ROJO_NO, False
    return "APROBADO", detalle, _VERDE_OK, True


def detalle_extra(estado: EstadoRevision, cfg: AppConfig) -> Optional[str]:
    """Segunda linea del cartel: lo fino del analisis, cuando hay algo fino que decir.

    Va aparte del detalle principal porque es lo que se lee DESPUES de decidir: cuanto
    acierta la memoria en casos igual de ajustados, y en que parte de la imagen esta la
    diferencia. Un porcentaje dice cuanto se parece; la zona dice donde mirar.
    """
    if len(estado.dientes) > 1:
        # Con varios dientes hay que decir cual se va a guardar, porque el que se archiva
        # es uno solo: marcar los dos de un saque etiquetaria mal el que no se miro.
        elegido = next(
            (n for n, d in enumerate(estado.dientes, start=1) if d.elegido), 1
        )
        numeros = " ".join(str(n) for n in range(1, len(estado.dientes) + 1))
        return (
            f"se va a guardar el diente {elegido}   -   con las teclas {numeros} "
            "elegis cual"
        )

    # NO ENCONTRE EL DIENTE: lo que se mira --y lo que se archiva-- es el cuadro entero.
    # Hay que decirlo porque el numero significa otra cosa en cada caso, y el operario no
    # tenia como distinguirlos. Medido sobre las 14 fotos del taller, comparando cada una
    # contra las otras trece: las 10 que salieron del cuadro entero dan 81.6% a 92.1% y
    # los 4 recortes de diente dan 39.0% a 68.6%, siendo todas la misma pieza para el. Lo
    # que separa esos dos grupos no es el filo: es el encuadre. Y si media coleccion se
    # junta de un modo y media del otro, el programa aprende eso.
    # Solo cuando el programa ESTABA buscando dientes. Con los recuadros apagados la pieza
    # es la foto a proposito, y avisar ahi seria un cartel permanente que no se puede
    # obedecer.
    if (
        getattr(cfg.interfaz, "recuadros_de_diente", False)
        and len(estado.dientes) == 1
        and estado.dientes[0].entero
    ):
        return "NO ENCUENTRO EL DIENTE: el numero es del cuadro entero - acerque la pieza"

    juicio = estado.juicio
    if juicio is None or not juicio.decidio:
        return None
    partes = []
    if juicio.confianza is not None:
        # "ASI DE PAREJO" SOLO SI EL NUMERO ES DE DECISIONES ASI DE PAREJAS. Con pocas
        # fotos la memoria no puede medir una banda alrededor de este margen y lo que
        # devuelve es su acierto global --ver Autoevaluacion.confianza()-- y entonces el
        # cartel tiene que decir ESO. Era el mismo numero mal nombrado que hizo que el
        # 16/11/2026 la pantalla dijera "en decisiones asi de ajustadas acierta 62%" en
        # todos los dientes, cuando ese 62% era el de casi toda la memoria.
        if juicio.confianza_por_banda:
            partes.append(
                f"asi de parejo, la memoria acierta "
                f"{juicio.confianza * 100:.0f}% de las veces"
            )
        else:
            partes.append(
                f"la memoria acierta {juicio.confianza * 100:.0f}% de las veces que decide"
            )
    elif juicio.fotos_en_memoria:
        partes.append("todavia hay pocas fotos para medir cuanto acierta")
    if juicio.zona:
        partes.append(f"la mayor diferencia esta {juicio.zona}")
    return "   -   ".join(partes) if partes else None


def _progreso_del_dataset(estado: EstadoRevision, cfg) -> str:
    """Que decir debajo de SIN MODELO.

    "todavia no hay modelo entrenado" era cierto y a la vez inutil: no dice que el programa
    aprende de las fotos que el operario archiva. Lo que se muestra es lo que la memoria ya
    sabe. Antes aca iba una meta --"aprobada 12/50"--; el taller pidio que no haya cupo que
    llenar, asi que lo que se informa es el estado, no cuanto falta.
    """
    if estado.resumen_memoria:
        return estado.resumen_memoria
    if not estado.conteos:
        # Se nombran los conceptos QUE HAY, no dos fijos: el taller los cambia desde el
        # panel, y mandarlo a guardar en una carpeta que ya no existe no ayuda a nadie.
        nombres = [c for c in getattr(cfg, "clases", []) if c][:3]
        if nombres:
            return "guarde fotos en " + " / ".join(n.upper() for n in nombres)
        return "cree un concepto y guarde fotos para que el programa aprenda"
    partes = [f"{clase} {cantidad}" for clase, cantidad in estado.conteos.items()]
    return "fotos guardadas:  " + "  ".join(partes)


def _boton_a_la_izquierda(
    img: np.ndarray, tope: int, y1: int, y2: int, clave: str, texto: str, color,
    botones: dict[str, Rect], etiquetas: list,
) -> int:
    """Pone un boton pegado a la izquierda de `tope`, si entra. Devuelve el nuevo tope.

    Si no entra no se dibuja, en vez de montarse sobre el de al lado. Todo lo que esta aca
    tiene su tecla, asi que un boton que no entra no deja a nadie sin poder hacer la
    operacion.
    """
    ancho, _ = tipografia.medir(texto, 21, negrita=True)
    x = tope - 12 - ancho - 2 * _RELLENO_BOTON
    ocupado = max((r[2] for r in botones.values() if r[0] < x), default=0)
    if x <= ocupado + 12:
        return tope
    rect = _boton_lindo(img, x, y1, y2, texto, color)
    botones[clave] = rect
    etiquetas.append((texto, rect, color, 21))
    return x


def _boton_criticar(
    img: np.ndarray, x: int, y1: int, y2: int, x_salir: int,
    botones: dict[str, Rect], etiquetas: list,
) -> None:
    """Pone CRITICAR a la derecha de lo ultimo que se dibujo, si entra sin echar a nadie.

    POR QUE RESERVA EL LUGAR DE CONCEPTOS. Los botones de la derecha piden lugar DESPUES
    que los de la izquierda, asi que uno de la izquierda que se estire hasta alla los deja
    afuera sin que nada lo avise. Y a dos de los cuatro conceptos del taller SOLO se llega
    por ese panel --las teclas rapidas alcanzan al primer concepto sano y al primero de
    defecto-- asi que perderlo cuesta mas que perder este boton, que tiene su tecla.
    Por eso el tope no es donde arranca SALIR: es donde arranca SALIR menos lo que mide
    CONCEPTOS, medido con la misma tipografia y no con un numero escrito a mano.

    DONDE ENTRA Y DONDE NO, medido componiendo esta pantalla con ANCHO_LIENZO=1280, las
    dos listas de conceptos y las dos versiones de Pillow que hay en la casa (12.2.0 en el
    .venv de los tests y 13.0.0 en el .venv-taller, que es la que va adentro del .exe; las
    dos miden igual):

        CRITICAR en cuerpo 21 ocupa 140 px (96 de texto + 2 x 22 de relleno)
        el tope para este boton queda en x=967: SALIR arranca en 1158 y CONCEPTOS pide 167

        en vivo, sin orden ......... la izquierda termina en 162, entra en 174-314
        en vivo, con orden ......... termina en 386 (REVISAR + ANOTAR), entra en 398-538
        en vivo, sierra completa ... termina en 448 (VOLVER + REVISAR), entra en 460-600
        congelada, config .......... termina en 646 (OTRA PIEZA + 2 GUARDAR), entra 658-798
        congelada, taller .......... termina en 866, pediria hasta 1018: NO ENTRA

    O sea que en la pantalla congelada del taller no se dibuja, igual que ya pasa con
    ORDENES: ahi el camino es la tecla, que queda escrita en el renglon de ayuda --medido,
    "teclas:  o ordenes   k criticar" ocupa 184 px de los 260 que hay-- y la pantalla en
    vivo, que es donde el programa anota los dientes solo, si tiene el boton.
    """
    ancho_c, _ = tipografia.medir("CRITICAR", 21, negrita=True)
    ancho_conceptos, _ = tipografia.medir("CONCEPTOS", 21, negrita=True)
    tope = x_salir - 12 - ancho_conceptos - 2 * _RELLENO_BOTON
    if x + ancho_c + 2 * _RELLENO_BOTON > tope - 12:
        return
    rect = _boton_lindo(img, x, y1, y2, "CRITICAR", _AMBAR)
    botones["criticar"] = rect
    etiquetas.append(("CRITICAR", rect, _AMBAR, 21))


def _boton_lindo(
    img: np.ndarray, x: int, y1: int, y2: int, texto: str, color, tamano: int = 21
) -> Rect:
    """Boton redondeado que se adapta a su texto. NO dibuja el texto: eso va despues."""
    ancho_texto, _ = tipografia.medir(texto, tamano, negrita=True)
    x2 = x + ancho_texto + 2 * _RELLENO_BOTON
    _rect_redondeado(img, (x, y1), (x2, y2), color, 10, -1)
    return (x, y1, x2, y2)


# Desde que parte del cuadro un recuadro deja de senalar algo. El 44%-100% que decia aca
# era de la camara anterior, que miraba el diente mucho mas de cerca. Medido de nuevo sobre
# las 14 fotos del microscopio de hoy a 640x480, sobre las CAJAS que devuelve
# dientes.detectar() --no sobre la mascara, que es de lo que habla dientes.AREA_MINIMA y
# es mucho mas chica--: 13 de las 14 dan UN solo recuadro, y ese recuadro ocupa
#
#     0.075  0.084  0.096  0.112  0.113  0.126  0.148  0.366  0.399  0.494  0.637
#     0.871  0.871          (mediana 0.148)
#
# o sea que con el encuadre de hoy el recuadro de un diente bien puesto es CHICO: 9 de 13
# por debajo del 44% y 10 de 13 por debajo de este corte, asi que en 10 de 13 fotos se
# dibuja. Las tres grandes --0.64, 0.87 y 0.87-- son recuadros que se comieron el cuadro,
# no dientes de cerca. La foto que queda da DOS cajas, de 0.069 y 0.085. Y cuando el corte
# por brillo no separa NADA, la caja es la foto entera, el 100%, no "72% o mas". Por el
# tamano no se puede saber si esta bien puesto: lo que se decide aca es solo si DIBUJARLO,
# porque un recuadro del tamano del panel no senala nada y tapa la pieza.
_AREA_PARA_DIBUJAR = 0.60


_COLORES_BARRA = {
    "bien": _VERDE_OK,
    "mal": _ROJO_NO,
    "duda": _AMBAR,
    "falta": _BORDE,
}


def _barra_de_dientes(lienzo, x1: int, y: int, x2: int, dientes: list[str]) -> None:
    """Un cuadrito por diente de la sierra: como viene y cuanto falta, de un vistazo.

    Va pegada abajo del cartel del veredicto y no en una pantalla aparte: el operario que
    esta pasando diente por diente mira ahi, y tener que abrir el panel de la orden para
    saber en cual va seria tener que soltar la pieza.
    """
    if not dientes:
        return
    ancho = x2 - x1
    paso = max(3, min(26, ancho // max(1, len(dientes))))
    alto = 22
    for indice, estado in enumerate(dientes):
        x = x1 + indice * paso
        if x + paso - 2 > x2:
            break
        color = _COLORES_BARRA.get(estado, _BORDE)
        cv2.rectangle(lienzo, (x, y), (x + max(2, paso - 3), y + alto), color, -1, cv2.LINE_AA)


def _color_de(diente: "DienteEnPantalla") -> tuple:
    """Verde si ese diente paso, rojo si no, ambar si no se pudo decidir."""
    if diente.aprobado is True:
        return _VERDE_OK
    if diente.aprobado is False:
        return _ROJO_NO
    return _AMBAR


def _marcar_dientes(
    lienzo, estado: EstadoRevision, vivo, x_panel: int, y_panel: int,
    ancho_panel: int, alto_panel: int,
) -> list[tuple[str, tuple[int, int], tuple, int, bool]]:
    """Dibuja un recuadro sobre cada diente. Devuelve los textos para la pasada de texto.

    Con un solo diente encontrado se dibuja igual, salvo que la caja sea casi todo el cuadro
    (_AREA_PARA_DIBUJAR): ahi el recuadro seria el borde del panel y no agrega informacion.
    Medido sobre las 14 fotos de hoy, el unico recuadro ocupa de 0.075 a 0.871 del cuadro
    --mediana 0.148-- asi que se dibuja en 10 de 13. Antes aca decia que con un solo diente
    no se dibujaba nada, y eso era con el encuadre de la camara anterior.

    OJO con el porcentaje que va encima: con UN solo diente es el parecido medido sobre el
    CUADRO ENTERO --asi lo calcula _analizar_dientes, y por eso el cartel y el recuadro
    dicen lo mismo-- y no el de los pixeles que el recuadro encierra.
    """
    textos: list[tuple[str, tuple[int, int], tuple, int, bool]] = []
    if not estado.dientes or vivo is None:
        return textos
    # UN RECUADRO QUE ABARCA CASI TODO NO SE DIBUJA. El recuadro esta para decir CUAL
    # diente se esta mirando; si es practicamente el borde del panel no dice nada, tapa la
    # imagen y --esto es lo que paso en el taller-- parece que el programa se rompio. Se
    # dibuja solo cuando senala algo: cuando hay mas de uno, o cuando el unico es
    # bastante mas chico que el cuadro.
    if len(estado.dientes) == 1:
        x1, y1, x2, y2 = estado.dientes[0].caja
        alto_img, ancho_img = vivo.shape[:2]
        if (x2 - x1) * (y2 - y1) >= _AREA_PARA_DIBUJAR * alto_img * ancho_img:
            return textos

    escala, x0, y0 = _encaje(vivo, ancho_panel, alto_panel)
    for numero, diente in enumerate(estado.dientes, start=1):
        x1, y1, x2, y2 = diente.caja
        px1 = x_panel + x0 + int(x1 * escala)
        py1 = y_panel + y0 + int(y1 * escala)
        px2 = x_panel + x0 + int(x2 * escala)
        py2 = y_panel + y0 + int(y2 * escala)
        px1 = max(x_panel, min(px1, x_panel + ancho_panel - 2))
        px2 = max(px1 + 2, min(px2, x_panel + ancho_panel))
        py1 = max(y_panel, min(py1, y_panel + alto_panel - 2))
        py2 = max(py1 + 2, min(py2, y_panel + alto_panel))

        color = _color_de(diente)
        grosor = 5 if diente.elegido else 3
        _rect_redondeado(lienzo, (px1, py1), (px2, py2), color, 8, grosor)

        texto = "?" if diente.parecido is None else f"{diente.parecido * 100:.0f}%"
        if len(estado.dientes) > 1:
            texto = f"{numero}  {texto}"
        ancho_t, alto_t = tipografia.medir(texto, 26, negrita=True)
        # La etiqueta va ARRIBA de la caja, salvo que no entre y tenga que ir adentro.
        y_etiqueta = py1 - alto_t - 10
        if y_etiqueta < y_panel:
            y_etiqueta = py1 + 6
        _rect_redondeado(lienzo, (px1, y_etiqueta - 5),
                         (px1 + ancho_t + 20, y_etiqueta + alto_t + 7), color, 8, -1)
        textos.append((texto, (px1 + 10, y_etiqueta), _color_texto(color), 26, True))
    return textos


def _columnas_de_ejemplo(
    lienzo, estado: EstadoRevision, ejemplos: list["DienteEnPantalla"],
    x_panel: int, y_panel: int, ancho_panel: int, alto_panel: int,
) -> list[tuple[str, tuple[int, int], tuple, int, bool]]:
    """El panel derecho partido: una foto de ejemplo por diente, con su numero."""
    textos: list[tuple[str, tuple[int, int], tuple, int, bool]] = []
    cuantos = min(len(ejemplos), 3)
    ancho_col = (ancho_panel - (cuantos - 1) * 6) // cuantos
    alto_foto = alto_panel - 30
    for indice in range(cuantos):
        diente = ejemplos[indice]
        numero = estado.dientes.index(diente) + 1 if diente in estado.dientes else indice + 1
        x = x_panel + indice * (ancho_col + 6)
        lienzo[y_panel : y_panel + alto_foto, x : x + ancho_col] = _encajar(
            diente.ejemplo, ancho_col, alto_foto
        )
        color = _color_de(diente)
        _rect_redondeado(lienzo, (x, y_panel), (x + ancho_col, y_panel + alto_foto),
                         color, 8, 3)
        etiqueta = f"{numero}  {diente.concepto or 'sin estado'}"
        ancho_t, _ = tipografia.medir(etiqueta, 18, negrita=True)
        tamano = 18
        while ancho_t > ancho_col - 8 and tamano > 11:
            tamano -= 1
            ancho_t, _ = tipografia.medir(etiqueta, tamano, negrita=True)
        textos.append((etiqueta, (x + 4, y_panel + alto_foto + 6), _TEXTO_TENUE, tamano, True))
    return textos


def componer_simple(
    vivo: np.ndarray,
    referencia: Optional[np.ndarray],
    cfg: AppConfig,
    estado: EstadoRevision,
    alto_maximo: Optional[int] = None,
) -> Pantalla:
    """La pantalla del taller: la sierra, el modelo y el resultado en dos palabras.

    Se dibuja en dos tiempos: primero TODAS las formas sobre el lienzo de OpenCV, y recien
    despues todo el texto, en una sola pasada de Pillow. Dibujar texto de a uno obligaria a
    convertir la imagen entera de BGR a RGB y de vuelta una vez por linea: veinte
    conversiones de 1280x672 en cada frame.
    """
    margen = _MARGEN_SIMPLE
    # La orden de afilado se lleva un renglon propio arriba de todo, y solo cuando hay una
    # abierta: es el dato que el operario necesita mirar entre diente y diente --en cual
    # va-- y no entra como aclaracion al costado de otra cosa.
    alto_orden = 28 if estado.orden_resumen else 0
    # La barra de dientes va DEBAJO del cartel de APROBADO/DESAPROBADO, que es donde el
    # operario ya esta mirando: asi ve el veredicto del diente y como viene la sierra sin
    # mover la vista.
    alto_barra = 34 if estado.barra_dientes else 0
    alto_cabecera, alto_resultado, alto_botones = (
        _ALTO_CABECERA + alto_orden, _ALTO_RESULTADO, _ALTO_BOTONES,
    )
    alto_fijo = _ALTO_FIJO_SIMPLE + alto_orden + alto_barra
    ancho_panel = (ANCHO_LIENZO - 3 * margen) // 2
    alto_img, ancho_img = vivo.shape[:2]
    alto_panel = max(220, int(ancho_panel * alto_img / max(1, ancho_img)))

    if alto_maximo is not None:
        alto_panel = max(
            _ALTO_MINIMO_PANEL, min(alto_panel, int(alto_maximo) - alto_fijo)
        )

    alto_total = alto_fijo + alto_panel
    lienzo = np.full((alto_total, ANCHO_LIENZO, 3), _FONDO, np.uint8)

    x_izq, x_der = margen, 2 * margen + ancho_panel
    y_panel = alto_cabecera

    # ---------------- formas ----------------
    _tarjeta(lienzo, (x_izq - 3, y_panel - 3),
             (x_izq + ancho_panel + 3, y_panel + alto_panel + 3))
    if vivo is not None:
        lienzo[y_panel : y_panel + alto_panel, x_izq : x_izq + ancho_panel] = _encajar(
            vivo, ancho_panel, alto_panel
        )

    # El recuadro de cada diente, con su porcentaje. Lo que va adentro del recuadro es el
    # NUMERO, no la palabra: el color ya dice si paso o no, y el porcentaje es el dato que
    # el operario puede discutir. "APROBADO" ahi arriba seria la misma palabra dos veces.
    etiquetas_diente = _marcar_dientes(lienzo, estado, vivo, x_izq, y_panel,
                                       ancho_panel, alto_panel)

    ejemplos = [d for d in estado.dientes if d.ejemplo is not None]
    _tarjeta(lienzo, (x_der - 3, y_panel - 3),
             (x_der + ancho_panel + 3, y_panel + alto_panel + 3))
    if len(ejemplos) > 1:
        # Varios dientes a la vista: a la derecha va el ejemplo de CADA UNO, con el mismo
        # numero que su recuadro, para que se vea contra que se comparo cada cual.
        etiquetas_diente += _columnas_de_ejemplo(
            lienzo, estado, ejemplos, x_der, y_panel, ancho_panel, alto_panel
        )
    elif referencia is not None:
        lienzo[y_panel : y_panel + alto_panel, x_der : x_der + ancho_panel] = _encajar(
            referencia, ancho_panel, alto_panel
        )

    # El cartelito de CONGELADA va ABAJO a la izquierda: arriba choca con la etiqueta del
    # primer diente, que es el porcentaje y es lo que hay que poder leer.
    y_congelada = y_panel + alto_panel - 44
    if estado.congelado:
        ancho_c, _ = tipografia.medir("CONGELADA", 17, negrita=True)
        _rect_redondeado(
            lienzo, (x_izq + 10, y_congelada),
            (x_izq + 10 + ancho_c + 24, y_congelada + 34), _FONDO, 8, -1,
        )

    titulo, detalle, color, aprobado = estado_resultado(estado, cfg)
    y_res = y_panel + alto_panel + margen
    _tarjeta(lienzo, (margen, y_res), (ANCHO_LIENZO - margen, y_res + alto_resultado),
             _SUPERFICIE, 16)

    radio = alto_resultado // 2 - 22
    cx = margen + 30 + radio
    cy = y_res + alto_resultado // 2
    _icono_veredicto(lienzo, (cx, cy), radio, aprobado, color)

    x_texto = cx + radio + 34
    valor = coincidencia(estado.veredicto, cfg) if estado.congelado else None
    if valor is not None:
        _barra_coincidencia(lienzo, x_texto, cy + 36, ANCHO_LIENZO - margen - 30,
                            valor, float(cfg.interfaz.umbral_aprobacion), color)

    if estado.barra_dientes:
        _barra_de_dientes(lienzo, margen, y_res + alto_resultado + 8,
                          ANCHO_LIENZO - margen, estado.barra_dientes)

    y1 = alto_total - alto_botones + 14
    y2 = y1 + 48
    botones: dict[str, Rect] = {}
    # EL TAMANO DEL TEXTO VIAJA EN LA ETIQUETA. Antes la pasada de texto lo adivinaba con
    # `24 if texto_boton == "REVISAR" else 21`, atado al nombre del boton: con la sierra
    # completa REVISAR pasa a cuerpo 21 y VOLVER A LA ORDEN a 24, y esa regla dibujaba los
    # dos con el cuerpo del otro --el texto se salia de su recuadro-- porque el rectangulo
    # ya estaba medido con el cuerpo de verdad.
    etiquetas: list[tuple[str, Rect, tuple, int]] = []
    # SALIR manda a la derecha y se calcula ANTES que todo lo demas: con nombres de
    # concepto largos, los botones de guardar seguian creciendo y se metian abajo de SALIR.
    # Como boton_en() se queda con el primero que encuentra y los de guardar se insertan
    # antes, el clic en SALIR archivaba una foto en vez de cerrar el programa.
    ancho_salir, _ = tipografia.medir("SALIR", 21, negrita=True)
    x_salir = ANCHO_LIENZO - margen - ancho_salir - 2 * _RELLENO_BOTON
    if estado.congelado:
        # Los destinos rapidos salen de los conceptos que haya: con el esquema de siempre
        # son "aprobada" y "rechazada", pero si el taller creo otros, los botones los
        # siguen. Lo que no entre en la barra se alcanza desde el panel de CONCEPTOS.
        destinos = estado.botones_guardar or [
            ("aprobada", "GUARDAR BUENA", False),
            ("rechazada", "GUARDAR MALA", True),
        ]
        rapidos: list[tuple[str, str, tuple]] = [("seguir", "OTRA PIEZA", _SUPERFICIE)]
        for clave, etiqueta, es_defecto in destinos[:2]:
            rapidos.append((clave, etiqueta, _ROJO_NO if es_defecto else _VERDE_OK))
        for clave, texto_boton, color_boton in rapidos:
            x = margen if not botones else max(r[2] for r in botones.values()) + 12
            ancho_boton, _ = tipografia.medir(texto_boton, 21, negrita=True)
            if x + ancho_boton + 2 * _RELLENO_BOTON > x_salir - 12:
                # No entra: no se dibuja, en vez de montarse sobre SALIR. La tecla sigue
                # archivando igual, y el panel de CONCEPTOS llega a todos los destinos.
                continue
            rect = _boton_lindo(lienzo, x, y1, y2, texto_boton, color_boton)
            botones[clave] = rect
            etiquetas.append((texto_boton, rect, color_boton, 21))
        # CRITICAR VA AL FINAL DE LOS DE GUARDAR, no antes: si no entrara uno de guardar
        # por culpa de este, el operario no podria archivar la foto que esta mirando, y
        # archivar es lo que le ensena al programa. Este, en cambio, tiene su tecla.
        if estado.se_puede_criticar and botones:
            _boton_criticar(
                lienzo, max(r[2] for r in botones.values()) + 12, y1, y2, x_salir,
                botones, etiquetas,
            )
    else:
        # LA SIERRA COMPLETA FRENA ESTA PANTALLA, y el boton de salir del freno va primero.
        # Con todos los dientes tocados el programa dejo de anotar --mira la guarda de la
        # captura automatica en run_live-- y lo unico que queda por hacer esta en la
        # pantalla de la orden: pasar a la sierra siguiente, sacar el informe o cerrarla.
        # Antes el camino eran tres teclas que solo decia un cartel que se borraba ('o',
        # ENTER y 's'), asi que el operario que no lo leyo a tiempo se quedaba en una
        # pantalla que parecia andar y no anotaba nada.
        termino = bool(estado.sierra_completa and estado.orden_resumen)
        x = margen
        if termino:
            rect_v = _boton_lindo(lienzo, x, y1, y2, "VOLVER A LA ORDEN", _AZUL, 24)
            botones["volver_a_la_orden"] = rect_v
            etiquetas.append(("VOLVER A LA ORDEN", rect_v, _AZUL, 24))
            x = rect_v[2] + 12
        # REVISAR SIGUE ESTANDO con la sierra completa --congelar no anota nada, y el
        # operario puede querer archivar una foto mas para la memoria-- pero pasa a gris y
        # a cuerpo chico: con dos botones azules pegados, el que apura la mano aprieta el
        # que no era, y el que importa aca es el de volver.
        #
        # LOS DOS ENTRAN, medido con tipografia.medir y el ANCHO_LIENZO de verdad (1280):
        # VOLVER A LA ORDEN ocupa 286 px en 24 negrita y REVISAR 132 px en 21, asi que la
        # izquierda termina en x=448. SALIR arranca en x=1158 y los de la derecha piden
        # lugar desde ahi: CONCEPTOS en x=979 y ORDENES en x=827. Sobran 379 px.
        tamano_revisar = 21 if termino else 24
        color_revisar = _SUPERFICIE if termino else _AZUL
        rect = _boton_lindo(lienzo, x, y1, y2, "REVISAR", color_revisar, tamano_revisar)
        botones["revisar"] = rect
        etiquetas.append(("REVISAR", rect, color_revisar, tamano_revisar))
        # Con una orden abierta, el boton para anotar el diente a mano. Va en vivo y no
        # congelado porque es ahi donde el operario esta pasando la sierra: anotar es
        # decir "este ya lo mire", no archivar la foto.
        #
        # Y NO VA CON LA SIERRA COMPLETA: ahi anotar a mano no puede anotar nada --anotar()
        # devuelve None-- y un boton que no puede hacer su trabajo es lo mismo que un boton
        # que no hace nada. Lo unico que dejaba era el cartel de las tres teclas.
        if estado.orden_resumen and not termino:
            x = rect[2] + 12
            ancho_a, _ = tipografia.medir("ANOTAR DIENTE", 21, negrita=True)
            if x + ancho_a + 2 * _RELLENO_BOTON < x_salir - 12:
                rect_a = _boton_lindo(lienzo, x, y1, y2, "ANOTAR DIENTE", _VERDE_OK)
                botones["anotar"] = rect_a
                etiquetas.append(("ANOTAR DIENTE", rect_a, _VERDE_OK, 21))
        # CRITICAR EL VEREDICTO QUE ESTA EN PANTALLA. Va aca, en la pantalla en vivo, que es
        # donde el programa anota los dientes solo: el operario pasa la sierra, lee
        # "DIENTE 9: Dientes_rotos" y si eso esta mal este es el boton. Tambien esta con la
        # sierra completa --el ultimo diente anotado sigue siendo criticable-- y con la
        # imagen congelada, mas arriba.
        if estado.se_puede_criticar:
            _boton_criticar(
                lienzo, max(r[2] for r in botones.values()) + 12, y1, y2, x_salir,
                botones, etiquetas,
            )

    rect_salir = _boton_lindo(lienzo, x_salir, y1, y2, "SALIR", _SUPERFICIE)
    botones["salir"] = rect_salir
    etiquetas.append(("SALIR", rect_salir, _SUPERFICIE, 21))

    # Los de la derecha se van acomodando hacia la izquierda y se saltean si no entran:
    # ninguno puede montarse sobre los de guardar, que son los que deciden si una sierra
    # se tira o no. CONCEPTOS pide lugar primero porque es el unico camino para llegar a
    # los destinos que no entraron en la barra; cambiar de foto de modelo se puede hacer
    # igual con la tecla 'm'.
    tope = _boton_a_la_izquierda(
        lienzo, x_salir, y1, y2, "conceptos", "CONCEPTOS", _AZUL, botones, etiquetas
    )
    # ORDENES: LA UNICA ENTRADA VISIBLE AL HISTORIAL. Cuando se saco "ORDEN DE AFILADO" de
    # la lista de CONCEPTOS --porque el taller pidio que las ordenes fueran una cosa aparte--
    # no quedo en esta pantalla ni un boton ni un texto que llevara a las ordenes: la unica
    # entrada era la tecla 'o', que no esta escrita en ninguna parte. Un operario que no la
    # sepa no puede cargar ni mirar una orden, y es la pantalla desde donde se contesta un
    # reclamo. Pide lugar DESPUES de CONCEPTOS y ANTES de OTRO MODELO porque cambiar de foto
    # de modelo no es un camino unico --la tecla 'm' hace lo mismo y el panel tambien-- y
    # esto si lo es.
    #
    # Y NO ANTES DE CONCEPTOS, aunque ORDENES sea camino unico: CONCEPTOS tambien lo es.
    # Las teclas rapidas solo alcanzan al primer concepto sano y al primero de defecto
    # ('a' y 'r'), asi que con los cuatro conceptos que tiene el taller hay dos a los que
    # SOLO se llega por ese panel. Medido: si ORDENES pidiera lugar primero, en la pantalla
    # congelada del taller entraria ORDENES (x=1006) y se caeria CONCEPTOS (x=827, hacia
    # falta x>878). Se cambiaba un camino unico por otro, y de la pantalla congelada se
    # vuelve a la de en vivo --donde ORDENES entra-- con la barra espaciadora.
    #
    # MEDIDO con tipografia.medir en 21 negrita y el ANCHO_LIENZO de verdad (1280 px), con
    # las dos listas de conceptos (la del config y la de verdad del taller):
    #
    #   el boton ORDENES ocupa 140 px: 96 de texto + 2 x 22 de relleno
    #   la barra va de x=18 a x=1262 y SALIR arranca en x=1158
    #
    #   en vivo (REVISAR), con y sin orden abierta: la izquierda termina en x=386;
    #       entran CONCEPTOS (x=979), ORDENES (x=827) y OTRO MODELO (x=618)
    #   congelada, conceptos del config (GUARDAR BUENA / GUARDAR MALA): la izquierda
    #       termina en x=646; entran CONCEPTOS y ORDENES, y NO ENTRA OTRO MODELO
    #       (x=618, hacia falta x>658). Antes de agregar ORDENES, entraba.
    #   congelada, conceptos del taller (GUARDAR SIERRA_NUEVA_TP / GUARDAR DIENTES_ROTOS):
    #       la izquierda termina en x=866 y despues de CONCEPTOS quedan 89 px libres:
    #       NO ENTRA ORDENES (hacia falta un boton de menos de 89 px, o sea 44 px de texto)
    #       ni OTRO MODELO.
    #
    # O SEA QUE HAY UN CASO EN QUE NO ENTRA, y es el del taller: la pantalla congelada. Por
    # eso la tecla queda ESCRITA abajo, al lado del titulo SIERRA; mira el renglon de ayuda.
    tope = _boton_a_la_izquierda(
        lienzo, tope, y1, y2, "ordenes", "ORDENES", _AZUL, botones, etiquetas
    )
    # Cambiar de modelo solo tiene sentido si hay mas de uno cargado.
    if estado.posicion_referencia[1] > 1:
        tope = _boton_a_la_izquierda(
            lienzo, tope, y1, y2, "modelo", "OTRO MODELO", _SUPERFICIE, botones, etiquetas
        )

    rect_mensaje = None
    if estado.mensaje:
        ancho_m, alto_m = tipografia.medir(estado.mensaje, _CUERPO_CARTEL, negrita=True)
        x_m = (ANCHO_LIENZO - ancho_m) // 2
        y_m = y_panel + alto_panel - alto_m - 30
        _rect_redondeado(
            lienzo, (x_m - _AIRE_CARTEL, y_m - 10),
            (x_m + ancho_m + _AIRE_CARTEL, y_m + alto_m + 12), _VERDE_OK, 12, -1,
        )
        rect_mensaje = (x_m, y_m)

    # ---------------- texto, todo de una pasada ----------------
    with tipografia.Pincel(lienzo) as pincel:
        titulo_modelo = "MODELO APROBADO"
        if len(ejemplos) > 1:
            titulo_modelo = "ASI SE VE CADA ESTADO"
        elif estado.nombre_referencia:
            titulo_modelo = f"MODELO: {estado.nombre_referencia.upper()}"
            cual, cuantos = estado.posicion_referencia
            if cuantos > 1:
                titulo_modelo += f"   ({cual} de {cuantos})"
        for x, titulo_col in ((x_izq, "SIERRA"), (x_der, titulo_modelo)):
            ancho_t, alto_t = tipografia.medir(titulo_col, 20, negrita=True)
            pincel.texto(titulo_col, (x + (ancho_panel - ancho_t) // 2,
                                      alto_cabecera - alto_t - 12), _TEXTO_TENUE, 20, True)

        if estado.orden_resumen:
            pincel.texto(estado.orden_resumen, (margen + 2, 6), _TEXTO, 19, True)
            if estado.progreso_automatico:
                # Al lado de la orden: el operario que esta pasando la sierra mira ahi, y
                # necesita saber si tiene que esperar un segundo mas o mover la pieza.
                ancho_o, _ = tipografia.medir(estado.orden_resumen, 19, negrita=True)
                pincel.texto(estado.progreso_automatico,
                             (margen + 2 + ancho_o + 28, 8), _TEXTO_TENUE, 17)

        # LOS BOTONES QUE NO ENTRARON SE NOMBRAN CON SU TECLA. Si no se dice en ningun
        # lado, para el operario esa pantalla no existe: _boton_a_la_izquierda no dibuja lo
        # que no entra, y los nombres de concepto del taller son largos.
        #
        # QUE QUEDA ESCRITO EN CADA CASO, medido componiendo esta pantalla con
        # ANCHO_LIENZO=1280 y las dos listas de conceptos (la del config,
        # 'aprobada'/'rechazada', y la de verdad del taller, que da los botones GUARDAR
        # SIERRA_NUEVA_TP y GUARDAR DIENTES_ROTOS):
        #
        #   config, en vivo ........................ entran todos, no se escribe nada
        #   config, congelada, 1 foto de modelo .... entran todos, no se escribe nada
        #   config, congelada, 4 fotos de modelo ... "teclas:  m modelo"      118 px
        #   taller, en vivo ........................ entran todos, no se escribe nada
        #   taller, congelada, 1 foto de modelo .... "teclas:  o ordenes"      115 px
        #   taller, congelada, 4 fotos de modelo ... "teclas:  o ordenes   m modelo"  196 px
        #
        # ESTO ES LO QUE SALVA EL CASO DEL TALLER, donde el boton ORDENES no entra en la
        # barra: la tecla 'o' queda escrita, que es el unico camino que queda desde la
        # pantalla congelada sin volver primero a la de en vivo.
        #
        # Y EL RENGLON TIENE UN TOPE MEDIDO: arranca en x=20 y el titulo SIERRA --centrado
        # sobre el recuadro de la imagen-- va de x=290 a x=358, asi que hay 270 px y se
        # corta en 260 para dejar aire. Los 196 px del caso de arriba entran; los tres
        # juntos ocuparian 287 y se montarian sobre el titulo. Cuando no entra se cae el
        # ULTIMO, que es el modelo: es el unico de los tres que no es un camino unico --la
        # foto de modelo tambien se elige desde el config-- y de los otros dos depende poder
        # guardar una foto y poder abrir una orden.
        # CRITICAR ENTRA EN ESTA LISTA ANTES QUE EL MODELO Y DESPUES DE LAS ORDENES. Es un
        # camino unico igual que los dos primeros --no hay otra forma de contradecir un
        # veredicto-- pero de los otros dos depende poder archivar una foto y poder abrir
        # una orden, que son el trabajo del dia. Y solo se nombra cuando hay veredicto que
        # criticar: nombrar la tecla cuando no hay nada que contradecir seria prometer una
        # pantalla que no se va a abrir.
        faltan = [
            (tecla, nombre)
            for clave, tecla, nombre in (("conceptos", "c", "conceptos"),
                                         ("ordenes", "o", "ordenes"),
                                         ("criticar", "k", "criticar"),
                                         ("modelo", "m", "modelo"))
            if clave not in botones
            and (clave != "modelo" or estado.posicion_referencia[1] > 1)
            and (clave != "criticar" or estado.se_puede_criticar)
        ]
        while faltan:
            ayuda = "teclas:  " + "   ".join(f"{t} {n}" for t, n in faltan)
            if tipografia.medir(ayuda, 15)[0] <= 260 or len(faltan) == 1:
                pincel.texto(ayuda, (margen + 2, 8 + alto_orden), _TEXTO_TENUE, 15)
                break
            faltan.pop()

        if referencia is None and not ejemplos:
            for i, linea in enumerate(("No hay fotos de modelo.", "",
                                       "Pone una pieza buena", "y apreta la tecla  f")):
                if linea:
                    pincel.texto(linea, (x_der + 26, y_panel + 52 + i * 34), _TEXTO_TENUE, 20)

        if estado.congelado:
            pincel.texto("CONGELADA", (x_izq + 22, y_congelada + 9), _TEXTO, 17, True)

        ancho_v, alto_v = tipografia.medir(titulo, 54, negrita=True)
        tamano_v = 54
        while x_texto + ancho_v > ANCHO_LIENZO - margen - 40 and tamano_v > 22:
            tamano_v -= 2
            ancho_v, alto_v = tipografia.medir(titulo, tamano_v, negrita=True)
        pincel.texto(titulo, (x_texto, cy - alto_v - 10),
                     color if aprobado is not None else _TEXTO, tamano_v, True)
        pincel.texto(detalle, (x_texto + 2, cy + 6), _TEXTO_TENUE, 19)

        # La segunda linea solo cabe cuando no hay barra de coincidencia, que ocupa ese
        # mismo renglon. Con la memoria no hay barra --no es una probabilidad-- asi que ahi
        # es donde va lo fino del analisis.
        if valor is None:
            extra = detalle_extra(estado, cfg)
            if extra:
                pincel.texto(extra, (x_texto + 2, cy + 34), _TEXTO_TENUE, 16)

        if valor is not None:
            texto_umbral = f"minimo {cfg.interfaz.umbral_aprobacion * 100:.0f}%"
            ancho_u, _ = tipografia.medir(texto_umbral, 16)
            pincel.texto(texto_umbral, (ANCHO_LIENZO - margen - 30 - ancho_u, cy + 60),
                         _TEXTO_TENUE, 16)

        for texto_d, posicion_d, color_d, tamano_d, negrita_d in etiquetas_diente:
            pincel.texto(texto_d, posicion_d, color_d, tamano_d, negrita_d)

        for texto_boton, rect, color_boton, tamano in etiquetas:
            ancho_b, alto_b = tipografia.medir(texto_boton, tamano, negrita=True)
            pincel.texto(
                texto_boton,
                (rect[0] + ((rect[2] - rect[0]) - ancho_b) // 2,
                 rect[1] + ((rect[3] - rect[1]) - alto_b) // 2),
                _color_texto(color_boton), tamano, True,
            )

        if rect_mensaje is not None and estado.mensaje:
            pincel.texto(estado.mensaje, rect_mensaje, _TEXTO, _CUERPO_CARTEL, True)

    return Pantalla(imagen=lienzo, botones=botones)
