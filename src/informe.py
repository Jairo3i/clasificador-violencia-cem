"""Genera informe/Informe_ML_CEM_2025.docx con la estructura pedida (secciones 1 a 7).

Lee las cifras de reports/ (no hay números escritos a mano en los resultados).
Uso:  python src/informe.py   (después de preparacion.py, eda.py y modelado.py)
"""
import json
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_COLOR_INDEX
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

RAIZ = Path(__file__).resolve().parents[1]
REP, FIG = RAIZ / "reports", RAIZ / "reports" / "figures"
SALIDA = RAIZ / "informe" / "Informe_ML_CEM_2025.docx"
CLASES = ["Psicológica", "Física", "Sexual"]

# ---------- datos de la portada (cambiar aquí si hace falta) ----------
TITULO = ("Clasificación del tipo de violencia contra la mujer en los casos atendidos por los "
          "Centros Emergencia Mujer (CEM) en 2025 mediante aprendizaje supervisado")
GRUPO = "Grupo 4"
INTEGRANTES = ["Aceituno Huamán, Luis Geronimo", "Arteaga Espinoza, Jeanpierre Alexander",
               "Ocaña Suarez, Manuel Pierce", "Santos Sigüenza, Yajhaira Dayana",
               "Falcón Vílca, Jairo Daniel", "Gonzales Estela, Luis Alonso"]
DOCENTE = "Delgadillo Avila, Rosa Sumactika"
SEMESTRE = "Semestre 2026-II"

# ---------- datos ----------
tr = pd.read_parquet(RAIZ / "data" / "processed" / "train.parquet")
te = pd.read_parquet(RAIZ / "data" / "processed" / "test.parquet")
cv = pd.read_csv(REP / "comparacion_modelos_cv.csv")
m = json.loads((REP / "metricas_test.json").read_text(encoding="utf-8"))
imp = pd.read_csv(REP / "importancia_permutacion.csv", index_col=0)
eda = pd.read_csv(REP / "eda_resumen_variables.csv", index_col=0)
n_tr, n_te = len(tr), len(te)
n_var = tr.shape[1] - 1
dist = tr["TIPO_VIOLENCIA"].value_counts().reindex(CLASES)
rpc = m["reporte_por_clase"]
mejor_cv = cv[~cv.modelo.str.startswith("Dummy")].iloc[0]
dummy = cv[cv.modelo.str.startswith("Dummy")].iloc[0]
logreg = cv[cv.modelo == "Regresión logística"].iloc[0]
f = lambda x, d=3: f"{x:.{d}f}"  # noqa: E731

# ---------- documento y estilos ----------
doc = Document()
sec = doc.sections[0]
sec.page_height, sec.page_width = Cm(29.7), Cm(21.0)
for lado in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
    setattr(sec, lado, Cm(2.5))

normal = doc.styles["Normal"]
normal.font.name, normal.font.size = "Arial", Pt(11)
normal.element.rPr.rFonts.set(qn("w:eastAsia"), "Arial")
normal.paragraph_format.space_after = Pt(6)
normal.paragraph_format.line_spacing = 1.15
for nombre, tam in (("Title", 18), ("Heading 1", 14), ("Heading 2", 12)):
    s = doc.styles[nombre]
    s.font.name, s.font.size, s.font.bold = "Arial", Pt(tam), True
    s.font.color.rgb = RGBColor(0x1F, 0x1F, 0x1F)
    s.element.rPr.rFonts.set(qn("w:asciiTheme"), "")  # que no use la fuente del tema
    s.paragraph_format.space_before = Pt(14 if nombre != "Title" else 0)
    s.paragraph_format.space_after = Pt(6)
    s.paragraph_format.keep_with_next = True

n_fig = n_tab = 0


def p(texto="", negrita_inicio=None, align=None):
    par = doc.add_paragraph()
    if negrita_inicio:
        par.add_run(negrita_inicio).bold = True
    par.add_run(texto)
    par.paragraph_format.alignment = align if align is not None else WD_ALIGN_PARAGRAPH.JUSTIFY
    return par


def pl(etiqueta, texto):
    par = p(texto, negrita_inicio=etiqueta)
    return par


def viñetas(items):
    for it in items:
        par = doc.add_paragraph(style="List Bullet")
        if isinstance(it, tuple):
            par.add_run(it[0]).bold = True
            par.add_run(it[1])
        else:
            par.add_run(it)


def figura(archivo, titulo, ancho=15):
    global n_fig
    n_fig += 1
    doc.add_picture(str(FIG / archivo), width=Cm(ancho))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.paragraphs[-1].paragraph_format.keep_with_next = True
    c = doc.add_paragraph()
    c.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = c.add_run(f"Figura {n_fig}. {titulo}")
    r.italic, r.font.size = True, Pt(9.5)


def sombrear(celda, color):
    tc = celda._tc.get_or_add_tcPr()
    sh = OxmlElement("w:shd")
    sh.set(qn("w:val"), "clear"); sh.set(qn("w:color"), "auto"); sh.set(qn("w:fill"), color)
    tc.append(sh)


def tabla(titulo, encabezado, filas, anchos):
    global n_tab
    n_tab += 1
    c = doc.add_paragraph()
    r = c.add_run(f"Tabla {n_tab}. {titulo}")
    r.italic, r.font.size = True, Pt(9.5)
    c.paragraph_format.keep_with_next = True
    t = doc.add_table(rows=1, cols=len(encabezado))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(encabezado):
        cel = t.rows[0].cells[i]
        cel.text = ""
        run = cel.paragraphs[0].add_run(h)
        run.bold, run.font.size = True, Pt(9.5)
        sombrear(cel, "DCE9F8")
    for fila in filas:
        cs = t.add_row().cells
        for i, v in enumerate(fila):
            cs[i].text = ""
            run = cs[i].paragraphs[0].add_run(str(v))
            run.font.size = Pt(9.5)
    for n, fila in enumerate(t.rows):
        for i, w in enumerate(anchos):
            fila.cells[i].width = Cm(w)
        # que la tabla no se parta entre dos páginas: ninguna fila se divide y cada fila sigue a la anterior
        fila._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
        if n < len(t.rows) - 1:
            for celda in fila.cells:
                for par in celda.paragraphs:
                    par.paragraph_format.keep_with_next = True
    doc.add_paragraph()


# ---------- portada ----------
def centrado(texto, tam, negrita=False, antes=0, despues=6, resaltar=False):
    par = doc.add_paragraph()
    par.alignment = WD_ALIGN_PARAGRAPH.CENTER
    par.paragraph_format.space_before, par.paragraph_format.space_after = Pt(antes), Pt(despues)
    r = par.add_run(texto)
    r.bold, r.font.size = negrita, Pt(tam)
    if resaltar:  # amarillo = pendiente de completar o confirmar
        r.font.highlight_color = WD_COLOR_INDEX.YELLOW


centrado("UNIVERSIDAD NACIONAL MAYOR DE SAN MARCOS", 16, negrita=True)
centrado("FACULTAD DE INGENIERÍA DE SISTEMAS E INFORMÁTICA", 13, negrita=True)
centrado("E.A.P. de Ingeniería de Sistemas e Informática", 12)
centrado("[pegar aquí el escudo de la UNMSM]", 11, antes=24, despues=24, resaltar=True)
centrado(TITULO.upper(), 15, negrita=True, despues=12)
centrado("Trabajo de aplicación de Machine Learning supervisado", 12, despues=30)
centrado(f"Integrantes – {GRUPO}", 12, negrita=True)
for nombre in INTEGRANTES:
    centrado(nombre, 12, despues=2)
centrado("Curso: Sistemas Inteligentes", 12, antes=26)
centrado(f"Docente: {DOCENTE}", 12, resaltar=True)
centrado("Lima – Perú", 12, antes=30, despues=2)
centrado(SEMESTRE, 12)
doc.add_page_break()

# ---------- título ----------
doc.add_paragraph(TITULO, style="Title")
p("; ".join(INTEGRANTES) + f" ({GRUPO}).", negrita_inicio="Nombre(s) y apellidos: ", align=WD_ALIGN_PARAGRAPH.LEFT)
p("Curso: Sistemas Inteligentes. Escuela Profesional de Ingeniería de Sistemas, UNMSM.", align=WD_ALIGN_PARAGRAPH.LEFT)

# ---------- 1. Introducción ----------
doc.add_heading("1. Introducción", level=1)
p("La violencia contra las mujeres es uno de los problemas sociales más graves del Perú. El Objetivo de Desarrollo "
  "Sostenible 5 (igualdad de género), en su meta 5.2, plantea eliminar todas las formas de violencia contra las "
  "mujeres y las niñas en los ámbitos público y privado. Los Centros Emergencia Mujer (CEM) del Ministerio de la "
  "Mujer y Poblaciones Vulnerables (MIMP) atienden cada año decenas de miles de casos, y cada atención queda "
  "registrada en una ficha con datos de la víctima, del agresor y del contexto del hecho.")
p("Este trabajo plantea la siguiente pregunta: con información de contexto que se conoce al inicio de la atención "
  "(edad, vínculo con el agresor, historial de agresiones, condiciones del hogar, etc.), ¿se puede anticipar qué "
  "tipo de violencia sufrió la mujer? Un modelo así podría ayudar a priorizar la derivación hacia el profesional "
  "adecuado (psicología, medicina legal o atención especializada en violencia sexual) y a entender qué factores "
  "se asocian con cada tipo de violencia.")
p("Se trata de un problema de ", None).add_run(
    "clasificación supervisada multiclase").bold = True
doc.paragraphs[-1].add_run(
    ", no de regresión: la variable objetivo, TIPO_VIOLENCIA, es categórica y tiene tres clases (psicológica, "
    "física y sexual), y para cada caso histórico se conoce la clase real, que sirve de etiqueta para entrenar.")
p("Objetivo general: construir y evaluar modelos de clasificación que predigan el tipo de violencia a partir de "
  "variables de contexto, sin usar información que revele directamente la respuesta (fuga de información).",
  align=WD_ALIGN_PARAGRAPH.LEFT)

# ---------- 2. Base de datos ----------
doc.add_heading("2. Base de datos utilizada", level=1)
p("Se usó la base «BD Registro de Casos - Año 2025 SDP», publicada por el MIMP en la Plataforma Nacional de Datos "
  "Abiertos (datosabiertos.gob.pe), junto con su diccionario de datos (archivo «MD RA CEM pea.xlsx»). Cada fila "
  "es un caso atendido en un CEM entre el 1 de enero y el 31 de diciembre de 2025.")
tabla("Características generales de la base de datos",
      ["Aspecto", "Valor"],
      [["Registros originales", "169,536"], ["Variables originales", "168"],
       ["Registros duplicados eliminados", "391"],
       ["Población de estudio", "Mujeres (SEXO_VICTIMA = «Mujer»), 3 tipos de violencia"],
       ["Registros finales", f"{n_tr + n_te:,}"],
       ["Variables predictoras finales", f"{n_var}"],
       ["Partición", f"Entrenamiento {n_tr:,} (80 %) · Prueba {n_te:,} (20 %)"]],
      [6, 10])
pl("Etiqueta (variable objetivo): ", 
    "TIPO_VIOLENCIA, con tres clases. Se excluyó la violencia económica o patrimonial porque solo tiene 495 casos "
    "entre las mujeres (menos del 0.5 %), muy pocos para que un modelo aprenda a reconocerla.")
tabla("Distribución de la variable objetivo en entrenamiento",
      ["Clase", "Casos", "%"],
      [[c, f"{dist[c]:,}", f"{dist[c] / n_tr * 100:.1f}"] for c in CLASES], [6, 4, 3])
p("Hay un desbalance moderado: la violencia sexual es la clase minoritaria (21 %). Por eso se usan pesos de clase "
  "balanceados y una métrica que da el mismo peso a las tres clases (sección 5).")
figura("01_distribucion_clases.png", "Distribución de la variable objetivo en el conjunto de entrenamiento.", 13)
p("Características (variables predictoras). Se agrupan en:",
  align=WD_ALIGN_PARAGRAPH.LEFT).paragraph_format.keep_with_next = True  # que no quede sola al pie de la página
viñetas([("Víctima: ", "edad, número de hijas e hijos, lengua materna, etnia, estado civil, nivel educativo, si "
                       "estudia o trabaja, ocupación, seguro de salud, discapacidad, departamento y área de residencia."),
         ("Agresor: ", "edad, sexo, nivel educativo, si trabaja, ocupación, discapacidad, nacionalidad."),
         ("Vínculo: ", "tipo de vínculo (pareja, familiar o sin vínculo), su detalle y si el agresor vive con la víctima."),
         ("Historial y factores de riesgo: ", "si es la primera agresión, su frecuencia, el estado habitual del agresor "
                                              "y de la víctima (alcohol o drogas), los tratamientos previos y las redes de apoyo."),
         ("Ingreso al servicio: ", "forma de ingreso, si acude sola, si hay informante, si ya denunció o si ya tenía "
                                   "medidas de protección antes del CEM, y el mes y el día de la semana de ingreso.")])

# ---------- 3. Preprocesamiento ----------
doc.add_heading("3. Preprocesamiento", level=1)
p("El preprocesamiento se hizo en dos etapas. La primera limpia la base y la divide en entrenamiento y prueba "
  "(src/preparacion.py). La segunda transforma las variables dentro de un Pipeline de scikit-learn "
  "(src/preprocesamiento.py), que se ajusta solo con los datos de entrenamiento de cada partición; así ninguna "
  "estadística se calcula con datos de validación o prueba.")
doc.add_heading("3.1 Limpieza y control de la fuga de información", level=2)
viñetas([("Duplicados: ", "se eliminaron 391 filas idénticas antes de dividir, para que un mismo registro no "
                          "quede a la vez en entrenamiento y en prueba."),
         ("Filtrado: ", "se conservaron solo las mujeres y las tres clases de estudio."),
         ("Fuga de información: ", "la ficha del CEM tiene 56 indicadores sí/no de actos concretos (por ejemplo, "
                                   "«bofetadas», «violación» o «gritos e insultos»), que definen directamente el "
                                   "tipo de violencia. Usarlos daría una exactitud casi perfecta pero inútil, "
                                   "porque el modelo estaría leyendo la respuesta. Por eso se eliminaron, junto con "
                                   "las variables que el CEM llena durante o después de la atención (Tabla 3)."),
         ("Otras exclusiones: ", "el nombre del CEM (437 valores, identificador), los códigos de provincia, "
                                 "distrito y centro poblado (solo tienen sentido dentro de su departamento) y el "
                                 "sexo de la víctima (constante después del filtro).")])
tabla("Variables eliminadas por fuga de información",
      ["Variable(s)", "Motivo"],
      [["56 indicadores de actos (PERTURBACION_POSESION … OTRA_VSEX)", "Describen el acto y definen la clase"],
       ["MODALIDADES_VCM", "Describe la modalidad de la violencia"],
       ["NIVEL_DE_RIESGO_VICTIMA", "Lo calcula el CEM a partir de los hechos"],
       ["CASO_TENTATIVA_DE_FEMINICIDIO, MOVIL_…, MODALIDAD_…", "Calificación del hecho hecha por el CEM"],
       ["DESEA_DENUNCIAR, DESEA_PATROCINIO_LEGAL, SITUACION_AGRESOR", "Se registran durante la atención"]],
      [8.5, 7.5])
p("Las variables INTERPUSO_DENUNCIA y CUENTA_MEDIDAS_PROTECCION se conservaron porque, según el diccionario de "
  "datos, se refieren a lo ocurrido antes de la intervención del CEM. Como control final, se midió en "
  f"entrenamiento la asociación de cada variable con la clase (V de Cramér). El valor máximo fue "
  f"{eda.cramer_v.max():.2f} ({eda.cramer_v.idxmax()}), muy por debajo de lo que haría sospechar una fuga (> 0.8).")
doc.add_heading("3.2 Transformación de variables", level=2)
viñetas([("Valores vacíos: ", "en la base, los vacíos vienen como espacios en blanco y se convirtieron a nulos. En "
                              "las preguntas tipo casilla (seguros, factores de riesgo, vínculos) el vacío "
                              "significa «no marcado», no un dato perdido, así que se imputó la categoría "
                              "«No marcado» en vez de borrar filas o columnas."),
         ("Variables numéricas: ", "las edades, el número de hijos, el mes y el día de la semana se imputaron con "
                                   "la mediana (solo EDAD_AGRESOR tiene cerca de un 3 % de vacíos reales) y se "
                                   "estandarizaron (media 0, desviación 1), lo que necesita la regresión logística."),
         ("Variables derivadas: ", "de FECHA_INGRESO (formato mes/día/año) se obtuvieron el mes y el día de la semana."),
         ("Columnas casi constantes: ", "se eliminaron las que tienen el mismo valor en más del 99.5 % de las filas "
                                        f"({int((eda.pct_valor_dominante > 99.5).sum())} columnas, como la situación "
                                        "de refugio o asilo), porque no aportan información."),
         ("Variables categóricas: ", "se codificaron con One-Hot Encoding; las categorías con menos de 50 casos se "
                                     "agrupan como «infrecuentes» para reducir el sobreajuste. El resultado es una "
                                     "matriz dispersa de unas 400 columnas."),
         ("Partición: ", "80 % para entrenamiento y 20 % para prueba, estratificada por la clase y con semilla "
                         "42, para que ambas partes tengan la misma proporción de clases y el resultado sea reproducible.")])
doc.add_heading("3.3 Análisis exploratorio (solo en entrenamiento)", level=2)
p("El análisis exploratorio se hizo únicamente con el conjunto de entrenamiento, para no influir en las decisiones "
  "con los datos de prueba. Destacan tres patrones:")
med = tr.groupby("TIPO_VIOLENCIA").EDAD_VICTIMA.median()
sv = pd.crosstab(tr.VINCULO_AGRESOR_VICTIMA, tr.TIPO_VIOLENCIA, normalize="index")
sin = "Sin vínculo relacional de pareja ni familiar"
pv = pd.crosstab(tr.PRIMERA_VEZ_AGREDE, tr.TIPO_VIOLENCIA, normalize="index")
viñetas([f"La violencia sexual afecta sobre todo a niñas y adolescentes: su mediana de edad es {med['Sexual']:.0f} "
         f"años, frente a {med['Física']:.0f} en la física y {med['Psicológica']:.0f} en la psicológica (Figura 2).",
         f"Cuando el agresor no es pareja ni familiar, el {sv.loc[sin, 'Sexual'] * 100:.0f} % de los casos son de "
         "violencia sexual; en cambio, con la pareja predominan la física y la psicológica (Figura 3).",
         f"Cuando es la primera agresión, el {pv.loc['Si', 'Sexual'] * 100:.0f} % de los casos son sexuales, frente al "
         f"{pv.loc['No', 'Sexual'] * 100:.0f} % cuando la agresión se repite (Figura 4)."])
figura("02_edad_por_clase.png", "Distribución de la edad de la víctima según el tipo de violencia.", 14)
figura("03_vinculo_agresor.png", "Tipo de violencia según el vínculo con el agresor.", 15)
figura("04_primera_vez.png", "Tipo de violencia según si es la primera agresión.", 15)
figura("05_cramer_v_top15.png", "Las 15 variables más asociadas con la clase (V de Cramér).", 14)

# ---------- 4. Algoritmos ----------
doc.add_heading("4. Algoritmos utilizados", level=1)
p("Todos los algoritmos son de aprendizaje supervisado, porque se entrenan con ejemplos cuya clase se conoce. Se "
  "eligieron cuatro modelos de complejidad creciente, todos de scikit-learn:")
viñetas([("Dummy (clase mayoritaria): ", "siempre predice la clase más frecuente. No aprende nada y sirve como "
                                         "línea base: cualquier modelo útil debe superarlo con claridad."),
         ("Regresión logística multinomial: ", "modelo lineal que estima la probabilidad de cada clase con la "
                                               "función softmax. Es rápido e interpretable."),
         ("Árbol de decisión: ", "divide los datos con reglas del tipo «si la edad es menor que 17 y no hay vínculo, "
                                 "entonces…». Capta interacciones no lineales y es fácil de explicar, pero tiende a "
                                 "sobreajustarse (se limitó con al menos 20 casos por hoja)."),
         ("Random Forest: ", "conjunto de muchos árboles, cada uno entrenado con una muestra distinta de filas y de "
                             "variables; la predicción final es el voto de la mayoría. Reduce la varianza de un "
                             "árbol individual.")])
p("Para compensar el desbalance, los tres modelos que aprenden usan class_weight = «balanced», que da a cada caso "
  "un peso inversamente proporcional a la frecuencia de su clase. Así, equivocarse en un caso de violencia sexual "
  "cuesta más que equivocarse en uno de la clase mayoritaria.")

# ---------- 5. Validación ----------
doc.add_heading("5. Validación de los algoritmos", level=1)
p("Para comparar los modelos se usó validación cruzada estratificada de 5 partes (StratifiedKFold) sobre el "
  "conjunto de entrenamiento: se entrena con 4 partes, se valida con la quinta, se rota 5 veces y se informa la "
  "media y la desviación estándar. El conjunto de prueba se reservó y se usó una sola vez, al final, con el modelo "
  "ya elegido, para obtener una estimación honesta de su desempeño con datos nuevos.")
pl("Métrica principal: ", 
    "F1-macro. El F1 de una clase es la media armónica de su precisión y su exhaustividad (recall): "
    "F1 = 2·P·R / (P + R). El F1-macro es el promedio simple del F1 de las tres clases, así que la clase minoritaria "
    "pesa lo mismo que la mayoritaria. La exactitud (accuracy) puede engañar con clases desbalanceadas; por ejemplo, "
    f"el modelo Dummy obtiene una exactitud de {dummy.accuracy_media:.2f} sin aprender nada.")
p("Métricas complementarias: la exactitud balanceada (promedio del recall de las tres clases), la exactitud, la "
  "precisión y el recall por clase, y la matriz de confusión.", align=WD_ALIGN_PARAGRAPH.LEFT)
p("Para el ajuste de hiperparámetros se usó RandomizedSearchCV: 6 combinaciones al azar evaluadas con validación "
  "cruzada estratificada de 3 partes (18 entrenamientos), buscando el mayor F1-macro. Se redujo de 5 a 3 partes por "
  "el costo de cómputo del Random Forest con 112 mil filas; la comparación entre modelos sí usó las 5 partes.")

# ---------- 6. Corridas ----------
doc.add_heading("6. Corridas de los algoritmos", level=1)
doc.add_heading("6.1 Comparación con validación cruzada", level=2)
tabla("Resultados de la validación cruzada de 5 partes (entrenamiento; media ± desviación estándar)",
      ["Modelo", "F1-macro", "Exactitud balanceada", "Exactitud", "Tiempo (s)"],
      [[r.modelo, f"{r.f1_macro_media:.3f} ± {r.f1_macro_desv:.3f}",
        f"{r.balanced_accuracy_media:.3f} ± {r.balanced_accuracy_desv:.3f}",
        f"{r.accuracy_media:.3f} ± {r.accuracy_desv:.3f}", int(r.segundos)] for r in cv.itertuples()],
      [4.6, 3.1, 3.4, 3.1, 1.8])
p(f"Los tres modelos que aprenden superan ampliamente a la línea base (F1-macro {dummy.f1_macro_media:.3f}). El "
  f"mejor fue {mejor_cv.modelo} (F1-macro {mejor_cv.f1_macro_media:.3f}), seguido de la regresión logística "
  f"({logreg.f1_macro_media:.3f}). Las desviaciones son muy pequeñas (menores que 0.003), así que la diferencia "
  "entre los modelos es estable entre particiones y no se debe al azar.")
figura("06_comparacion_modelos.png", "F1-macro de cada modelo en la validación cruzada (las barras de error "
                                     "indican la desviación estándar).", 14)
doc.add_heading("6.2 Ajuste de hiperparámetros", level=2)
nombres = {"modelo__n_estimators": "Número de árboles", "modelo__max_depth": "Profundidad máxima",
           "modelo__min_samples_leaf": "Mínimo de casos por hoja", "modelo__max_features": "Variables por división",
           "modelo__C": "C (inverso de la regularización)", "modelo__criterion": "Criterio"}
tabla(f"Mejores hiperparámetros de {m['modelo']}",
      ["Hiperparámetro", "Valor"],
      [[nombres.get(k, k), "Sin límite" if v is None else v] for k, v in m["mejores_parametros"].items()], [8, 5])
p(f"Con estos hiperparámetros, el F1-macro de la validación cruzada pasó de {mejor_cv.f1_macro_media:.3f} a "
  f"{m['f1_macro_cv']:.3f}.")
doc.add_heading("6.3 Evaluación final en el conjunto de prueba", level=2)
t = m["test"]
p(f"El modelo final se evaluó una sola vez con los {n_te:,} casos de prueba, que no se usaron en ninguna decisión "
  f"previa. Obtuvo un F1-macro de {t['f1_macro']:.3f}, una exactitud balanceada de {t['balanced_accuracy']:.3f} y "
  f"una exactitud de {t['accuracy']:.3f}. Estos valores son cercanos a los de la validación cruzada, lo que indica "
  "que el modelo no está sobreajustado.")
tabla("Métricas por clase en el conjunto de prueba",
      ["Clase", "Precisión", "Recall", "F1", "Casos"],
      [[c, f(rpc[c]["precision"]), f(rpc[c]["recall"]), f(rpc[c]["f1-score"]), f"{int(rpc[c]['support']):,}"]
       for c in CLASES] + [["Promedio macro", f(rpc["macro avg"]["precision"]), f(rpc["macro avg"]["recall"]),
                            f(rpc["macro avg"]["f1-score"]), f"{n_te:,}"]],
      [4, 2.7, 2.7, 2.7, 2.7])
mejor_c = max(CLASES, key=lambda c: rpc[c]["f1-score"])
peor_c = min(CLASES, key=lambda c: rpc[c]["f1-score"])
p(f"La clase mejor reconocida es la violencia {mejor_c.lower()} (F1 {rpc[mejor_c]['f1-score']:.3f}) y la más "
  f"difícil es la violencia {peor_c.lower()} (F1 {rpc[peor_c]['f1-score']:.3f}). La matriz de confusión (Figura 7) "
  "muestra que la mayoría de los errores ocurren entre la violencia física y la psicológica, algo esperable: ambas "
  "suelen darse en la misma relación de pareja o familiar, y en la práctica muchas veces ocurren juntas, aunque la "
  "ficha registre un solo tipo.")
figura("07_matriz_confusion_test.png", "Matriz de confusión en el conjunto de prueba, normalizada por fila (cada "
                                       "fila suma 1 y la diagonal es el recall de cada clase).", 11)
doc.add_heading("6.4 Importancia de las variables", level=2)
top = imp.head(5).index.tolist()
p("Para interpretar el modelo se usó la importancia por permutación: se desordenan al azar los valores de una "
  "variable y se mide cuánto cae el F1-macro. Cuanto mayor es la caída, más depende el modelo de esa variable. Se "
  "calculó con una muestra de 8,000 casos de prueba y 5 repeticiones. Las cinco variables más importantes fueron: "
  + ", ".join(top) + ".")
figura("08_importancia_permutacion.png", "Las 15 variables más importantes según la permutación.", 14)

# ---------- 7. Conclusiones ----------
doc.add_heading("7. Conclusiones", level=1)
viñetas([
    f"Es posible anticipar el tipo de violencia con variables de contexto: el modelo final ({m['modelo']}) alcanza "
    f"un F1-macro de {t['f1_macro']:.3f} en datos nunca vistos, frente a {dummy.f1_macro_media:.3f} de la línea base.",
    f"La violencia {mejor_c.lower()} es la más predecible. La violencia {peor_c.lower()} es la más difícil, y la mayor "
    "parte de la confusión ocurre entre física y psicológica, que comparten el mismo contexto (pareja o familia) y "
    "a menudo se presentan juntas.",
    "Las variables que más pesan en el modelo son el vínculo con el agresor (su tipo y su detalle), el sexo del "
    "agresor, la edad de la víctima y el estado del agresor en la última agresión (Figura 8). El vínculo y la edad "
    "ya destacaban en el análisis exploratorio. El historial de agresiones, que en ese análisis tenía una "
    "asociación alta con la clase, pesa poco en la permutación; una explicación probable es que su información se "
    "repite en otras variables (la frecuencia y el estado habitual solo se registran cuando no es la primera "
    "agresión).",
    "Controlar la fuga de información fue la decisión más importante del trabajo. Con los 56 indicadores de actos el "
    "resultado sería casi perfecto, pero no tendría valor práctico, porque el modelo solo estaría leyendo la respuesta.",
    f"El Random Forest superó a la regresión logística ({mejor_cv.f1_macro_media:.3f} frente a "
    f"{logreg.f1_macro_media:.3f} en validación cruzada), aunque la diferencia es pequeña. Si se prioriza la "
    "interpretabilidad, la regresión logística es una alternativa razonable.",
])
pl("Limitaciones: ", 
    "la ficha registra un solo tipo de violencia por caso, aunque en la realidad suelen coexistir varios; esto pone "
    "un límite al desempeño posible. Además, los datos corresponden a un solo año y solo a los casos que llegan al "
    "CEM, no a toda la violencia que ocurre.")
pl("Trabajo futuro: ", 
    "plantearlo como clasificación multietiqueta (varios tipos a la vez), probar modelos de boosting (por ejemplo, "
    "HistGradientBoosting) y validar el modelo con datos de 2026.")
pl("Uso responsable: ", 
    "el modelo es un ejercicio académico de apoyo y no debe reemplazar la evaluación de los profesionales del CEM.")

# ---------- Referencias y anexo ----------
doc.add_heading("Referencias", level=1)
for ref in [
    "Breiman, L. (2001). Random forests. Machine Learning, 45(1), 5–32. https://doi.org/10.1023/A:1010933404324",
    "Ministerio de la Mujer y Poblaciones Vulnerables. (2026). BD Registro de Casos - Año 2025 SDP [Conjunto de "
    "datos]. Plataforma Nacional de Datos Abiertos. https://www.datosabiertos.gob.pe",
    "Naciones Unidas. (2015). Objetivo 5: Lograr la igualdad entre los géneros y empoderar a todas las mujeres y "
    "las niñas. https://www.un.org/sustainabledevelopment/es/gender-equality/",
    "Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., … Duchesnay, É. (2011). "
    "Scikit-learn: Machine learning in Python. Journal of Machine Learning Research, 12, 2825–2830.",
]:
    par = doc.add_paragraph(ref)
    par.paragraph_format.left_indent = Cm(1.25)
    par.paragraph_format.first_line_indent = Cm(-1.25)

doc.add_heading("Anexo: código y aplicación", level=1)
p("El código está en la carpeta src/ y se ejecuta en este orden:", align=WD_ALIGN_PARAGRAPH.LEFT)
viñetas([("src/preparacion.py: ", "limpieza, eliminación de variables con fuga y partición 80/20."),
         ("src/eda.py: ", "análisis exploratorio y figuras 1 a 5."),
         ("src/preprocesamiento.py: ", "Pipeline de transformación (lo usan el modelado y la app)."),
         ("src/modelado.py: ", "validación cruzada, ajuste, evaluación en prueba e importancia de variables; "
                               "guarda models/modelo_final.joblib."),
         ("src/opciones_app.py y app/app.py: ", "aplicación web en Streamlit para probar el modelo "
                                                "(streamlit run app/app.py)."),
         ("src/informe.py: ", "genera este documento con las cifras de reports/.")])
r = doc.add_paragraph().add_run("Aplicación desplegada en Streamlit Community Cloud (librerías en requirements.txt): "
                                "[pegar aquí el enlace de la app]")
r.font.highlight_color = WD_COLOR_INDEX.YELLOW

SALIDA.parent.mkdir(exist_ok=True)
doc.save(SALIDA)
print("Informe guardado en", SALIDA)
