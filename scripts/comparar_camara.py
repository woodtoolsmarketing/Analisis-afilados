r"""Mide una camara candidata contra la que el taller usa hoy, ANTES de comprarla.

PARA QUE SIRVE
--------------
La pregunta "esta camara es mejor" no se contesta con megapixeles: se contesta con las
fotos puestas una al lado de la otra y pasadas por las MISMAS cuentas con las que el
programa decide. Este script hace eso. Se le dan las fotos sacadas con el equipo que se
esta mirando --un celular, una tablet, otro microscopio-- y contesta cuatro cosas:

  1. EL FILO QUEMADO, que es lo que mas importa. En las fotos del microscopio de hoy los
     pixeles en blanco puro (>=250, sin ninguna informacion) son el 4,1% de mediana, y en
     las dos fotos de Sierra_Nueva_TP son el 50,2% y el 51,4%, con una mancha blanca de
     640 px de ancho: el cuadro entero. Esa mancha cae justo sobre la plaquita, que es lo
     que decide si el diente esta afilado, asi que el programa esta comparando texturas
     alrededor de un agujero blanco. Mas rango dinamico es la ganancia mas grande que hay
     disponible, bastante mas que los megapixeles.

  2. SI LA OPTICA RESUELVE DE VERDAD. Medido sobre las 15 fotos de hoy: desenfocar medio
     pixel les come el 57% de la nitidez --queda el 43%-- y un pixel entero les deja el
     6%. O sea que los 640x480 estan llenos de detalle real, no de imagen estirada. Dos
     consecuencias: un sensor mejor SI captura mas, y medio pixel de vibracion arruina la
     foto, asi que la camara va montada y nunca en la mano.

  3. LA NITIDEZ, que es el filtro que decide si la foto entra o no al dataset
     (interfaz.nitidez_minima, hoy 30).

  4. EL VEREDICTO, que es la prueba de fuego: se arma una memoria con las fotos del
     candidato y se le pide la AUTOEVALUACION, que es la misma cuenta que el programa
     muestra en pantalla --esconde cada foto y le pregunta a las demas--. La vara: medido
     el 16/11/2026 con la coleccion del taller, de 15 fotos el programa decide sobre 13 y
     acierta 10, o sea 77%, y 12 de esas 13 decisiones quedan del lado correcto de la
     linea aprobado/rechazado. Una camara que no mejore ESE numero no mejora el programa,
     por linda que se vea la foto.

COMO SACAR LAS FOTOS DEL CANDIDATO
----------------------------------
Esto es la mitad del experimento. Sacadas de cualquier manera, el numero que sale no dice
nada:

  - EL APARATO MONTADO, no en la mano: medio pixel de temblor le come la mitad de la
    nitidez (ver el punto 2). Un brazo, un tripode, lo que sea, pero firme.
  - EL MISMO ENCUADRE que el microscopio de hoy: entre dos y tres dientes en el cuadro,
    con la plaquita ocupando cerca de un tercio del ancho. Si el candidato encuadra mucho
    mas ancho, se recorta a eso ANTES de correr el script: comparar encuadres distintos es
    comparar otra cosa.
  - LA LUZ DEL TALLER, la de todos los dias. Desde el 13/11 la pieza se ilumina a
    contraluz y eso cambia todo; una prueba con otra luz no sirve para decidir.
  - DE A VARIAS POR CONCEPTO: por lo menos 3 fotos de cada estado --el minimo que el
    programa pide para que un concepto pueda ser un veredicto-- y de por lo menos dos
    estados distintos, un filo sano y uno roto. Con una sola foto el script corre igual,
    pero solo contesta lo de la optica y no lo del veredicto, que es lo que importa.

COMO SE USA
-----------
Las fotos del candidato van en carpetas con el MISMO nombre de concepto que usa el taller:

    C:\prueba_celular\Sierra_Afilada\foto1.jpg
    C:\prueba_celular\Sierra_Afilada\foto2.jpg
    C:\prueba_celular\Dientes_rotos\foto1.jpg
    ...

y despues:

    python scripts/comparar_camara.py C:\prueba_celular

Con --coleccion se le dice contra que comparar, si la coleccion del taller no esta donde
el config la busca:

    python scripts/comparar_camara.py C:\prueba_celular --coleccion C:\Users\...\Afilado\data\coleccion

ESTE SCRIPT NO ESCRIBE NADA: ni en la coleccion del taller ni en la carpeta del candidato.
Solo lee y saca la cuenta por pantalla. La memoria que arma para medir vive en una carpeta
temporal y se borra sola.
"""

from __future__ import annotations

import argparse
import shutil
import statistics
import sys
import tempfile
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
if str(RAIZ / "src") not in sys.path:
    sys.path.insert(0, str(RAIZ / "src"))

from afilado import revision  # noqa: E402
from afilado.config import cargar_config, ruta_absoluta  # noqa: E402
from afilado.memoria import Memoria  # noqa: E402

_EXTENSIONES = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

# EL BLANCO SIN INFORMACION. Un pixel en 250 o mas ya no distingue nada: de ahi para
# arriba el sensor esta saturado y el filo es una mancha. No es 255 porque el JPEG mueve
# los valores un par de puntos al comprimir, asi que un filo quemado llega al disco con
# 251 o 253, y contarlo como bueno seria taparse un ojo.
_BLANCO = 250
# El otro extremo: negro aplastado. Importa menos --el fondo a contraluz es claro, no
# oscuro-- pero un HDR mal aplicado puede comerse la sombra del diente, que es la que da
# la forma.
_NEGRO = 5
# Los desenfoques con los que se pregunta si hay detalle de verdad. Medio pixel es el que
# separa "resuelve al limite del sensor" de "ya venia blanda": sobre las 15 fotos de hoy
# deja el 43%.
_SIGMAS = (0.5, 1.0)
# Cuanto tiene que cambiar un numero para llamarlo mejor o peor. Con pocas fotos, una
# diferencia mas chica que esto es ruido de la muestra, y vender como mejora algo que no
# se midio es el error que este script viene a evitar.
_BANDA_DE_EMPATE = 0.15


def _fotos_por_concepto(base: Path) -> dict[str, list[Path]]:
    """Las fotos agrupadas por carpeta, que es como el programa llama a los conceptos."""
    mapa: dict[str, list[Path]] = {}
    if not base.is_dir():
        return mapa
    for carpeta in sorted(p for p in base.iterdir() if p.is_dir()):
        # La papelera de la coleccion no es un concepto: son fotos que alguien borro.
        if carpeta.name.startswith("_"):
            continue
        fotos = sorted(
            p for p in carpeta.iterdir()
            if p.is_file() and p.suffix.lower() in _EXTENSIONES
        )
        if fotos:
            mapa[carpeta.name] = fotos
    sueltas = sorted(
        p for p in base.iterdir() if p.is_file() and p.suffix.lower() in _EXTENSIONES
    )
    if sueltas:
        # Las sueltas sirven para la optica; para el veredicto hacen falta conceptos.
        mapa["(sueltas)"] = sueltas
    return mapa


def _medir_optica(ruta: Path) -> Optional[dict]:
    """Las cuentas de la optica, sobre la foto TAL COMO SALIO de la camara.

    LA NITIDEZ VA APARTE, A 640x480, Y NO ES UN DETALLE: la varianza del laplaciano crece
    con el tamano de la imagen, asi que comparar la nitidez de una foto de 12 MP contra
    una de 640x480 le da ganador al mas grande siempre, sin que eso signifique que se vea
    mejor. El resto de las cuentas --el quemado, el negro y la respuesta al desenfoque--
    son porcentajes sobre la propia foto y no tienen ese problema.
    """
    img = cv2.imread(str(ruta))
    if img is None:
        return None
    gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # La mancha quemada mas ancha: un 4% repartido en puntitos no es lo mismo que un 4%
    # todo junto sobre la plaquita. Lo que arruina el veredicto es la mancha, no el total.
    mascara = (gris >= _BLANCO).astype(np.uint8)
    ancho_mancha = 0
    cuantas, _, stats, _ = cv2.connectedComponentsWithStats(mascara, 8)
    if cuantas > 1:
        mayor = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        ancho_mancha = int(stats[mayor, cv2.CC_STAT_WIDTH])

    base = revision.nitidez(img)
    retencion = {}
    for sigma in _SIGMAS:
        borrosa = cv2.GaussianBlur(img, (0, 0), sigma)
        retencion[sigma] = (revision.nitidez(borrosa) / base * 100) if base else float("nan")

    chica = cv2.resize(img, (640, 480), interpolation=cv2.INTER_AREA)
    return {
        "ruta": ruta,
        "megapixeles": img.shape[0] * img.shape[1] / 1e6,
        "nitidez_640": revision.nitidez(chica),
        "quemado": float((gris >= _BLANCO).mean() * 100),
        "mancha_relativa": ancho_mancha / img.shape[1] * 100,
        "negro": float((gris <= _NEGRO).mean() * 100),
        "retencion": retencion,
    }


def _resumir(medidas: list[dict]) -> dict:
    def mediana(clave):
        return statistics.median([m[clave] for m in medidas])

    return {
        "fotos": len(medidas),
        "megapixeles": mediana("megapixeles"),
        "nitidez_640": mediana("nitidez_640"),
        "quemado": mediana("quemado"),
        "quemado_peor": max(m["quemado"] for m in medidas),
        "mancha_relativa": mediana("mancha_relativa"),
        "mancha_peor": max(m["mancha_relativa"] for m in medidas),
        "negro": mediana("negro"),
        "retencion_05": statistics.median([m["retencion"][0.5] for m in medidas]),
        "retencion_10": statistics.median([m["retencion"][1.0] for m in medidas]),
        "bajo_minimo": None,
    }


def _veredicto_de_la_memoria(mapa: dict[str, list[Path]], cfg) -> Optional[dict]:
    """Arma una memoria con esas fotos y le pide que se mida contra si misma.

    Es la MISMA cuenta que el programa muestra en pantalla, con los mismos parametros del
    config del taller: asi el numero se puede comparar con el de hoy y no con una regla
    inventada aca. La memoria se arma en una carpeta temporal y con guardar=False, porque
    este script no escribe un solo byte en el taller.
    """
    conceptos = {k: v for k, v in mapa.items() if k != "(sueltas)"}
    if len(conceptos) < 2:
        return None
    temporal = Path(tempfile.mkdtemp(prefix="comparar_camara_"))
    try:
        memoria = Memoria(
            directorio=str(temporal),
            candidatas_por_concepto=cfg.memoria.candidatas_por_concepto,
            vecinos_por_concepto=cfg.memoria.vecinos_por_concepto,
            maximo_autoevaluacion=cfg.memoria.maximo_autoevaluacion,
            minimo_por_concepto=cfg.memoria.minimo_por_concepto,
        )
        memoria.sincronizar(conceptos, guardar=False)
        auto = memoria.autoevaluacion()
        return {
            "fotos": memoria.cantidad,
            "total": auto.total,
            "aciertos": auto.aciertos,
            "acierto": auto.acierto,
            "sin_decidir": auto.sin_decidir,
            "deciden": sorted(memoria.conceptos_que_deciden()),
        }
    finally:
        shutil.rmtree(temporal, ignore_errors=True)


def _linea_optica(titulo: str, r: dict, minimo_nitidez: float) -> None:
    print(f"  {titulo}")
    print(f"      fotos                     {r['fotos']}")
    print(f"      tamano                    {r['megapixeles']:.1f} MP de mediana")
    print(f"      nitidez (a 640x480)       {r['nitidez_640']:.0f}"
          f"   (el minimo para archivar es {minimo_nitidez:.0f})")
    print(f"      filo quemado              {r['quemado']:.1f}% de mediana, "
          f"peor foto {r['quemado_peor']:.1f}%")
    print(f"      mancha blanca mas ancha   {r['mancha_relativa']:.0f}% del cuadro, "
          f"peor foto {r['mancha_peor']:.0f}%")
    print(f"      negro aplastado           {r['negro']:.1f}%")
    print(f"      detalle a medio pixel     queda el {r['retencion_05']:.0f}%"
          f"   (a un pixel, {r['retencion_10']:.0f}%)")


def _comparar(nombre: str, candidato: float, vara: float, menos_es_mejor: bool,
              piso: float = 0.0) -> tuple[str, str]:
    """Un renglon de veredicto, con el empate declarado y no escondido.

    EL PISO ESTA PORQUE DOS NUMEROS CHICOS NO SE COMPARAN EN PORCENTAJE. Probando el
    script salio "negro aplastado: MEJOR 0.0 contra 0.0": los dos valores eran milesimas
    de punto y la cuenta relativa los convertia en una mejora del 100%. Abajo del piso los
    dos lados estan diciendo lo mismo --no hay nada de eso en la foto-- y el renglon tiene
    que decir IGUAL. Para porcentajes de pixeles el piso es 0.5%: sobre un cuadro de
    640x480 son 1536 pixeles, un cuadradito de 39x39, que ya no le tapa el filo a nadie.
    """
    if np.isnan(candidato) or np.isnan(vara):
        return f"      {nombre:<30} sin datos", "SIN DATOS"
    if max(candidato, vara) <= piso:
        marca = "IGUAL"
    else:
        if vara == 0:
            mejora = 0.0 if candidato == 0 else -1.0
        else:
            mejora = (vara - candidato) / abs(vara)
        if not menos_es_mejor:
            mejora = -mejora
        marca = ("IGUAL" if abs(mejora) < _BANDA_DE_EMPATE
                 else ("MEJOR" if mejora > 0 else "PEOR "))
    linea = f"      {nombre:<30} {marca}   {candidato:8.1f}  contra {vara:8.1f} de hoy"
    return linea, marca.strip()


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Mide una camara candidata contra la que usa el taller hoy.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("candidato", help="carpeta con las fotos del equipo que se evalua")
    parser.add_argument(
        "--coleccion", default=None,
        help="la coleccion del taller contra la que comparar; por defecto, data/coleccion "
             "donde la busca el config",
    )
    args = parser.parse_args(argv)

    cfg = cargar_config()
    base_vara = Path(args.coleccion) if args.coleccion else ruta_absoluta("data/coleccion")
    base_cand = Path(args.candidato)

    if not base_cand.is_dir():
        print(f"ERROR: no existe la carpeta del candidato: {base_cand}")
        return 2
    if not base_vara.is_dir():
        print(f"ERROR: no se encontro la coleccion del taller en {base_vara}.")
        print("       Pasala a mano con --coleccion. En el taller suele estar en")
        print(r"       ...\Afilado\data\coleccion, al lado del programa.")
        return 2
    # LAS FOTOS DEL REPO NO SON LA VARA. Adentro del repositorio hay fotos viejas sacadas
    # con un telefono, con otra luz y otro encuadre, que dan conclusiones OPUESTAS a las
    # del microscopio. Medir contra esas y comprar una camara con ese resultado seria
    # peor que no medir nada, asi que se avisa fuerte en vez de contestar callado.
    try:
        esta_en_el_repo = base_vara.resolve().is_relative_to(RAIZ)
    except (OSError, ValueError):
        esta_en_el_repo = False
    if esta_en_el_repo:
        print("CUIDADO: esa coleccion esta adentro del repositorio, no en el taller.")
        print("         Las fotos de data/ del repo son viejas, de telefono, con otra luz")
        print("         y otro encuadre: comparar contra ellas da conclusiones opuestas.")
        print("         La vara buena es la carpeta data/coleccion que esta al lado del")
        print("         programa del taller. Pasala con --coleccion.")
        print()

    mapa_vara = _fotos_por_concepto(base_vara)
    mapa_cand = _fotos_por_concepto(base_cand)
    if not mapa_cand:
        print(f"ERROR: no hay fotos en {base_cand}")
        return 2
    if not mapa_vara:
        print(f"ERROR: no hay fotos en la coleccion del taller ({base_vara}).")
        return 2

    medidas_vara = [m for m in (_medir_optica(r) for rs in mapa_vara.values() for r in rs)
                    if m is not None]
    medidas_cand = [m for m in (_medir_optica(r) for rs in mapa_cand.values() for r in rs)
                    if m is not None]
    if not medidas_vara or not medidas_cand:
        print("ERROR: no se pudo leer ninguna foto.")
        return 2

    vara, cand = _resumir(medidas_vara), _resumir(medidas_cand)
    minimo = float(cfg.interfaz.nitidez_minima)

    print()
    print("=" * 78)
    print("LA VARA DE HOY")
    print(f"  {base_vara}")
    _linea_optica(f"conceptos: {', '.join(mapa_vara)}", vara, minimo)
    print()
    print("EL CANDIDATO")
    print(f"  {base_cand}")
    _linea_optica(f"conceptos: {', '.join(mapa_cand)}", cand, minimo)

    print()
    print("=" * 78)
    print("LA OPTICA, criterio por criterio")
    # El piso de 0.5% es para los porcentajes de pixeles; la nitidez y la retencion no lo
    # necesitan porque nunca andan cerca de cero.
    filas = [
        _comparar("filo quemado (%)", cand["quemado"], vara["quemado"], True, piso=0.5),
        _comparar("mancha blanca (% del cuadro)", cand["mancha_relativa"],
                  vara["mancha_relativa"], True, piso=0.5),
        _comparar("negro aplastado (%)", cand["negro"], vara["negro"], True, piso=0.5),
        _comparar("nitidez a 640x480", cand["nitidez_640"], vara["nitidez_640"], False),
        _comparar("detalle a medio pixel (%)", cand["retencion_05"],
                  vara["retencion_05"], True),
    ]
    for linea, _marca in filas:
        print(linea)
    print()
    print("      EL FILO QUEMADO ES EL QUE MANDA: esa mancha cae sobre la plaquita, que es")
    print("      lo que decide si el diente esta afilado. En 'detalle a medio pixel' mejor")
    print("      es MAS BAJO: quiere decir que la foto tiene detalle fino de verdad.")
    # UNA FOTO BLANDA MIENTE SOBRE EL QUEMADO, y hay que decirlo donde se lee el numero.
    # Probando el script con las fotos de hoy desenfocadas a proposito (sigma 1.2), el
    # quemado bajo de 4,1% a 3,4% y salio "MEJOR": el desenfoque no recupera el filo, lo
    # desparrama, y los pixeles que estaban en 255 quedan en 248. Si la nitidez empeora,
    # el renglon del quemado no se puede leer como una mejora.
    if filas[3][1] == "PEOR" and filas[0][1] == "MEJOR":
        print()
        print("      OJO: el candidato salio MENOS NITIDO. Una foto blanda baja el quemado")
        print("      sola --desparrama el blanco en vez de recuperarlo-- asi que ese MEJOR")
        print("      del filo quemado no vale. Primero hay que igualar la nitidez.")

    print()
    print("=" * 78)
    print("EL VEREDICTO DEL PROGRAMA (la memoria escondiendo cada foto y preguntando)")
    for etiqueta, mapa in (("hoy      ", mapa_vara), ("candidato", mapa_cand)):
        resultado = _veredicto_de_la_memoria(mapa, cfg)
        if resultado is None:
            print(f"  {etiqueta}: NO SE PUEDE MEDIR: hacen falta por lo menos dos conceptos")
            print(f"             con fotos, y {cfg.memoria.minimo_por_concepto} fotos en "
                  f"cada uno para que pueda ser veredicto.")
            continue
        acierto = resultado["acierto"]
        cuanto = f"{acierto * 100:.0f}%" if acierto is not None else "sin decisiones"
        print(f"  {etiqueta}: {resultado['fotos']} fotos, decide sobre {resultado['total']}"
              f" y acierta {resultado['aciertos']} -> {cuanto}")
        if resultado["sin_decidir"]:
            print(f"             {resultado['sin_decidir']} sin decidir: su concepto no "
                  f"llega a {cfg.memoria.minimo_por_concepto} fotos")
        print(f"             conceptos que pueden ser veredicto: "
              f"{', '.join(resultado['deciden']) or 'ninguno'}")

    print()
    print("  ESTE es el numero que decide la compra: una camara que saque fotos mas lindas")
    print("  pero no lo suba, no mejora el programa. Y para que los dos lados se comparen")
    print("  derecho conviene sacar la MISMA cantidad de fotos por concepto que tiene la")
    print("  coleccion de hoy: mas fotos por concepto suben el acierto solas.")
    print("=" * 78)
    print()
    print("LO QUE ESTE SCRIPT NO CONTESTA, y hay que probar aparte:")
    print("  - si el aparato aguanta un turno entero sin recalentar ni frenarse;")
    print("  - si la pantalla se lee con la luz del taller;")
    print("  - si el equipo sostiene el mismo encuadre todos los dias sin volver a montarlo.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
