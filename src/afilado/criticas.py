"""Las CRITICAS: cuando el operario le discute un veredicto al programa, queda escrito.

QUE PROBLEMA RESUELVE
---------------------
El programa dice "DESAPROBADO - se parece a Dientes_rotos (76%)". Si eso esta mal, hasta
ahora el taller no tenia como decirlo. Podia archivar la foto en otro concepto --el boton
GUARDAR-- pero eso es otra cosa: archivar dice "esta pieza es de este tipo" y no dice
que el programa se equivoco, ni en que, ni cuanto. Medido en la unica orden del taller
juzgada por el programa (5113546): 15 dientes, los 15 anotados solos como Dientes_rotos
con parecidos de 63% a 82%, y ni un solo renglon donde el operario pudiera contradecirlo.

UNA CRITICA ES DOS COSAS A LA VEZ
---------------------------------
1) LA FOTO VA AL CONCEPTO QUE EL OPERARIO DICE. Eso es lo que llega al modelo: la carpeta
   data/coleccion/<concepto> es de donde scripts/construir_clasificacion.py arma el dataset
   y de ahi sale el .pt que entrena afilado.cli.train. Es tambien lo que la memoria compara
   en el acto, asi que el veredicto siguiente ya la tiene en cuenta.
2) QUEDA ANOTADO QUE EL PROGRAMA SE EQUIVOCO, y en que. Eso es este cuaderno. La foto sola
   no lo dice: una vez archivada en Sierra_Afilada, nada en el disco cuenta que el programa
   habia dicho Dientes_rotos al 76%. Y eso es justo lo que hace falta para saber si el
   modelo nuevo arreglo los casos que el viejo erraba.

SE AGREGA AL FINAL Y NUNCA SE REESCRIBE
---------------------------------------
Una linea de JSON por critica. No se lee el archivo entero para volver a escribirlo: un
corte de luz en medio de eso se lleva TODAS las criticas, y en esta PC el corte de luz no
es hipotetico --por eso las ordenes se guardan con archivo temporal y os.replace--. Aca
alcanza con agregar: lo peor que puede pasar es que la ultima linea quede cortada, y
leer() saltea la linea que no se puede leer en vez de reventar.

LO QUE ESTE CUADERNO NO HACE
----------------------------
No entrena nada ni toca ningun modelo. Lo que entrena es la foto que quedo en el concepto;
esto es el registro de por que quedo ahi. Y no se lo muestra al operario en ninguna
pantalla: lo lee quien va a entrenar.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, fields
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from .config import ruta_absoluta

_log = logging.getLogger(__name__)

_ARCHIVO = "criticas.jsonl"


@dataclass
class Critica:
    """Un veredicto que el operario dice que esta mal, y que era en realidad."""

    # LO QUE DIJO EL PROGRAMA. `decia` es el concepto que nombro ("" si no nombro ninguno:
    # con "NO ESTOY SEGURO" hay veredicto que criticar y no hay concepto), `parecido` es
    # con cuanto, `cartel` es la palabra que estaba en la pantalla --APROBADO,
    # DESAPROBADO, PARECIDO 64%-- y `de_donde` es quien lo dijo: la memoria, la foto
    # archivada mas parecida o el modelo entrenado. Los cuatro, porque un dia que haya
    # modelo entrenado hara falta saber cual de los dos se equivocaba.
    decia: str = ""
    parecido: Optional[float] = None
    cartel: str = ""
    de_donde: str = ""

    # LO QUE DICE EL OPERARIO. `es` es el concepto que eligio.
    es: str = ""

    # LA FOTO, en ruta relativa a la carpeta data y con barras normales:
    # "coleccion/Sierra_Afilada/Sierra_Afilada_20261118_101112_345.jpg".
    #
    # RELATIVA Y COMPLETA, no el nombre pelado. Es la leccion que costo caro en las ordenes:
    # el campo `foto` de un diente guarda solo el nombre y por eso las 14 fotos que
    # nombraban las ordenes 123 y 1234 no se podian encontrar --estaban en la papelera de la
    # coleccion-- y el informe nombraba pruebas que nadie podia abrir. Con la carpeta
    # adentro, al menos se sabe en que concepto entro y se la puede buscar en _papelera.
    foto: str = ""
    # Por que la foto NO entro, cuando no entro: estaba movida, la camara congelada, o ya
    # estaba guardada. La critica se anota igual --el operario miro el diente de verdad y lo
    # que dice vale-- pero entonces no aporta nada al dataset y hay que poder saberlo.
    sin_foto: str = ""

    # DE QUE DIENTE SE HABLA. Vacio cuando la critica no es de ningun diente anotado: se
    # puede criticar un veredicto sin orden abierta, o antes de que el diente se anote.
    orden: str = ""
    sierra: int = 0
    diente: int = 0
    # La foto de prueba de ese diente, si la tenia. Es la que respalda el veredicto viejo.
    prueba: str = ""
    # Si el renglon de la orden quedo corregido. False con un diente al que no se llego o
    # cuando la orden no se pudo guardar; entonces el papel sigue diciendo lo de antes y
    # esto es lo unico que lo cuenta.
    corrigio_la_orden: bool = False

    instante: str = ""

    def en_pantalla_decia(self) -> str:
        """Lo que el programa decia, en un renglon, para mostrarlo antes de confirmar.

        El operario tiene que leer QUE esta contradiciendo antes de elegir: si la pantalla
        solo preguntara "en que concepto va esta foto", esto seria el boton de guardar de
        siempre y la critica podria terminar anotada contra un veredicto que ya no es el
        que el operario vio.
        """
        partes = [self.cartel]
        if self.decia:
            porcentaje = "" if self.parecido is None else f" al {self.parecido * 100:.0f}%"
            partes.append(f"{self.decia}{porcentaje}")
        if self.de_donde:
            partes.append(self.de_donde)
        return "   -   ".join(p for p in partes if p)

    def de_que_diente(self, con_orden: bool = True) -> str:
        """De que diente habla la critica. Vacio si no habla de ninguno.

        `con_orden` en False deja afuera el numero de orden, que es lo que no entra en la
        columna angosta del panel: medido, "diente 9 de la sierra 1 (orden 5113546)" se
        cortaba en "(orden 51135.." contra los 328 px que hay, y un numero de orden cortado
        a la mitad es peor que no ponerlo. El panel lo escribe aparte, en su renglon.
        """
        if not self.diente:
            return ""
        texto = f"diente {self.diente}"
        if self.sierra:
            texto += f" de la sierra {self.sierra}"
        if con_orden and self.orden:
            texto += f" (orden {self.orden})"
        return texto

    @classmethod
    def desde_datos(cls, datos: dict[str, Any]) -> "Critica":
        """Una critica desde un diccionario, IGNORANDO las claves que no conoce.

        Igual que ordenes.Diente.desde_datos: una version que escriba un campo mas no
        puede volver ilegible el cuaderno para una version anterior.
        """
        return cls(**{k: v for k, v in datos.items() if k in _CAMPOS})


_CAMPOS = frozenset(f.name for f in fields(Critica))


class Criticas:
    """El cuaderno de criticas de una instalacion: un archivo, y agregar al final."""

    def __init__(self, directorio: str = "data/criticas") -> None:
        self._base = ruta_absoluta(directorio)

    @property
    def archivo(self) -> Path:
        return self._base / _ARCHIVO

    def anotar(self, critica: Critica) -> Optional[Path]:
        """Agrega la critica al final del cuaderno. Devuelve el archivo, o None si no pudo.

        NO LEVANTA LA EXCEPCION. Quien llama esta en medio del bucle del taller con la
        sierra en la mano: si el disco esta lleno, lo que tiene que pasar es que la pantalla
        lo diga y el programa siga andando, no que se cierre. Queda en el registro.
        """
        if not critica.instante:
            critica.instante = datetime.now().strftime("%d/%m/%Y %H:%M:%S")
        linea = json.dumps(asdict(critica), ensure_ascii=False, sort_keys=True)
        try:
            self._base.mkdir(parents=True, exist_ok=True)
            with self.archivo.open("a", encoding="utf-8") as mano:
                mano.write(linea + "\n")
        except OSError as error:
            _log.error("no se pudo anotar la critica en %s: %s", self.archivo, error)
            return None
        _log.info(
            "critica anotada: decia %s (%s), el operario dice %s",
            critica.decia or "nada", critica.cartel or "sin cartel", critica.es,
        )
        return self.archivo

    def leer(self) -> list[Critica]:
        """Todas las criticas, en el orden en que se anotaron.

        Una linea que no se puede leer se SALTEA y queda en el registro: con un corte de luz
        la ultima puede haber quedado por la mitad, y perder las 200 anteriores por eso
        seria absurdo.
        """
        if not self.archivo.is_file():
            return []
        salida: list[Critica] = []
        try:
            texto = self.archivo.read_text(encoding="utf-8")
        except OSError as error:
            _log.error("no se pudo leer %s: %s", self.archivo, error)
            return []
        for numero, linea in enumerate(texto.splitlines(), start=1):
            if not linea.strip():
                continue
            try:
                datos = json.loads(linea)
            except ValueError:
                _log.warning("la linea %d de %s no se pudo leer", numero, self.archivo)
                continue
            if isinstance(datos, dict):
                salida.append(Critica.desde_datos(datos))
        return salida

    def cuantas(self) -> int:
        """Cuantas criticas hay anotadas."""
        return len(self.leer())

    def por_foto(self) -> dict[str, Critica]:
        """Las criticas por la ruta relativa de su foto, para cruzarlas con el dataset.

        Las que no dejaron foto no entran: no hay con que cruzarlas. Si dos criticas
        nombraran la misma foto queda la ULTIMA, que es la que vale.
        """
        return {c.foto: c for c in self.leer() if c.foto}
