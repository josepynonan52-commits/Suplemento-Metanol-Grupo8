# Suplemento: síntesis de metanol a partir de CO2 (Grupo 8)

Reproducción independiente de las tablas y figuras del artículo corregido.

## Ejecución
    pip install numpy scipy pandas matplotlib chemicals
    mkdir -p out && python analysis.py && python figs.py

`analysis.py` regenera los CSV de `out/` en una sola ejecución; `figs.py` regenera las figuras 3 a 7
(la figura 1 anotada necesita el PNG original del PFD en `../un/word/media/2.png`). La figura 2 se genera con `dot -Tpng fig2.dot`.

## Módulos
- `eqm.py`: Peng-Robinson, correlaciones de Mbatha y Graaf, equilibrio en extensiones (corrida E1).
- `thermo.py`: K° con datos estándar y Cp(T) de Poling (biblioteca chemicals).
- `kin.py`: reactor multitubular con cinética de Nestler, Ergun y balance de energía (corridas K1 a K5).

## Archivos de resultados
- `A_equilibrio_6995bar.csv`: equilibrio a 69,5 bar con cada constante (PR e ideal), extensiones, flujos y residuos.
- `B_multiarranque_estimaciones.csv`: 60 estimaciones iniciales (semilla 20261211) y su factibilidad.
- `C_barrido_presion.csv`: 5 a 80 bar, xi1, xi2, Q/K, raíces de la cúbica, TPD, residuos.
- `D_constantes.csv`, `D_K_vs_T.csv`: K° y cocientes Q.
- `E_reactor_cinetico.csv`, `E_perfiles_K1.csv`: corridas K1-K5 y perfiles axiales r1, r2, E1, E2, calor.
- `versiones.json`: versiones de Python y bibliotecas.

Pendiente del grupo: .ipynb original ejecutado, .dwxmz recalculado y CSV de corrientes de DWSIM.
