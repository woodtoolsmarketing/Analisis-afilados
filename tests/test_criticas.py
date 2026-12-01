"""El cuaderno de criticas: lo que queda escrito cuando el operario contradice al programa.

LO QUE MAS SE CUIDA
-------------------
1. Que una critica anotada NO SE PIERDA por culpa de otra. El archivo se escribe agregando
   al final y nunca reescribiendolo entero, asi que un corte de luz puede llevarse la
   ultima linea y ninguna mas; leer tiene que saltear esa linea rota en vez de devolver
   cero criticas.
2. Que un cuaderno escrito por una version que guarde un campo mas se siga leyendo. Es la
   misma leccion que costo una orden entera: Diente(**datos) hacia ilegible el archivo
   completo por una clave que esa version no conocia.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from afilado import config as config_mod
from afilado.criticas import Critica, Criticas


@pytest.fixture
def cuaderno(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Criticas:
    """Un cuaderno que cae adentro de tmp_path, como el del taller cae al lado del .exe."""
    monkeypatch.setattr(config_mod, "raiz_repo", lambda: tmp_path)
    return Criticas("data/criticas")


def _una(**extra) -> Critica:
    datos = dict(
        decia="Dientes_rotos", parecido=0.76, cartel="DESAPROBADO", de_donde="la memoria",
        es="Sierra_Afilada", foto="coleccion/Sierra_Afilada/Sierra_Afilada_1.jpg",
    )
    datos.update(extra)
    return Critica(**datos)


def test_una_critica_anotada_se_puede_volver_a_leer(cuaderno: Criticas) -> None:
    assert cuaderno.anotar(_una()) == cuaderno.archivo

    leidas = cuaderno.leer()

    assert len(leidas) == 1
    assert leidas[0].decia == "Dientes_rotos"
    assert leidas[0].es == "Sierra_Afilada"
    assert leidas[0].parecido == pytest.approx(0.76)


def test_la_critica_se_fecha_sola(cuaderno: Criticas) -> None:
    """Sin fecha, el cuaderno no sirve para lo unico para lo que se guarda: saber si el
    modelo nuevo arreglo lo que el viejo erraba. Hay que poder ordenarlas en el tiempo."""
    cuaderno.anotar(_una())

    assert cuaderno.leer()[0].instante


def test_cada_critica_es_un_renglon_y_se_agrega_al_final(cuaderno: Criticas) -> None:
    for numero in range(3):
        cuaderno.anotar(_una(diente=numero + 1))

    renglones = cuaderno.archivo.read_text(encoding="utf-8").splitlines()

    assert len(renglones) == 3
    assert [c.diente for c in cuaderno.leer()] == [1, 2, 3]


def test_una_linea_cortada_no_se_lleva_las_criticas_anteriores(cuaderno: Criticas) -> None:
    """Es lo que deja un corte de luz en la mitad de la escritura: media linea al final.

    Si leer() reventara ahi, el taller perderia TODAS las criticas por la ultima.
    """
    cuaderno.anotar(_una(diente=1))
    cuaderno.anotar(_una(diente=2))
    with cuaderno.archivo.open("a", encoding="utf-8") as mano:
        mano.write('{"decia": "Dientes_ro')

    leidas = cuaderno.leer()

    assert [c.diente for c in leidas] == [1, 2]


def test_un_cuaderno_con_un_campo_de_mas_se_sigue_leyendo(cuaderno: Criticas) -> None:
    """Lo escribio una version mas nueva. Perder el cuaderno entero por una clave que esta
    version no conoce es lo que ya paso con las ordenes, y ahi costo 40 dientes."""
    cuaderno.archivo.parent.mkdir(parents=True, exist_ok=True)
    cuaderno.archivo.write_text(
        '{"decia": "Dientes_rotos", "es": "Sierra_Afilada", "lo_que_venga": 7}\n',
        encoding="utf-8",
    )

    leidas = cuaderno.leer()

    assert len(leidas) == 1
    assert leidas[0].es == "Sierra_Afilada"


def test_sin_cuaderno_todavia_no_hay_criticas(cuaderno: Criticas) -> None:
    """Es el primer dia del taller: la carpeta no existe y nada tiene que romperse."""
    assert cuaderno.leer() == []
    assert cuaderno.cuantas() == 0


def test_si_no_se_puede_escribir_lo_dice_y_no_revienta(
    cuaderno: Criticas, monkeypatch: pytest.MonkeyPatch
) -> None:
    """El operario esta con la sierra en la mano: si el disco falla, el programa tiene que
    seguir andando y el cartel decirlo. Una excepcion aca cierra el programa en su cara."""
    def no_se_puede(*_a, **_k):
        raise OSError("disco lleno")

    monkeypatch.setattr(Path, "open", no_se_puede)

    assert cuaderno.anotar(_una()) is None


def test_las_criticas_se_pueden_cruzar_con_las_fotos_del_dataset(cuaderno: Criticas) -> None:
    """Para eso se guarda la ruta: quien entrena tiene que poder saber CUALES de las fotos
    del dataset entraron porque el programa se habia equivocado."""
    cuaderno.anotar(_una(foto="coleccion/Sierra_Afilada/a.jpg"))
    cuaderno.anotar(_una(foto="", sin_foto="IMAGEN MOVIDA"))

    por_foto = cuaderno.por_foto()

    assert list(por_foto) == ["coleccion/Sierra_Afilada/a.jpg"]


def test_lo_que_decia_el_programa_se_lee_en_un_renglon() -> None:
    """Es lo que el panel le muestra al operario antes de que elija: tiene que decir el
    cartel, el concepto, el porcentaje y quien lo dijo, porque eso es lo que se esta
    contradiciendo."""
    dicho = _una().en_pantalla_decia()

    assert "DESAPROBADO" in dicho
    assert "Dientes_rotos" in dicho
    assert "76%" in dicho
    assert "la memoria" in dicho


def test_cuando_el_programa_no_nombro_concepto_igual_se_lee() -> None:
    """Pasa con el veredicto que sale del parecido contra las fotos de modelo: hay cartel
    pero no hay concepto. El renglon no puede quedar con un 'al None%' adentro."""
    dicho = Critica(cartel="APROBADO", de_donde="comparando con las fotos de modelo")

    assert dicho.en_pantalla_decia() == "APROBADO   -   comparando con las fotos de modelo"


def test_sin_diente_la_critica_no_habla_de_ningun_renglon() -> None:
    """Y el panel lo tiene que poder decir: una critica sin diente no cambia el informe."""
    assert Critica(es="Sierra_Afilada").de_que_diente() == ""
    assert _una(diente=9, sierra=1, orden="5113546").de_que_diente() == (
        "diente 9 de la sierra 1 (orden 5113546)"
    )
    assert _una(diente=9, sierra=1, orden="5113546").de_que_diente(con_orden=False) == (
        "diente 9 de la sierra 1"
    )
