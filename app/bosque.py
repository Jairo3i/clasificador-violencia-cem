"""Mirar dentro del Random Forest: el voto de cada árbol y el camino que sigue un caso dentro de un árbol.

El modelo final es un Pipeline: primero el preprocesamiento (relleno de vacíos, one-hot y escalado) y
después el RandomForestClassifier con 150 árboles. Cada árbol hace preguntas sobre las columnas ya
transformadas, por ejemplo «VINCULO_PAREJA_Conviviente» (1 si el vínculo es conviviente, 0 si no) o
«EDAD_VICTIMA» escalada. Aquí esas preguntas se traducen a texto que se entiende.
"""
import math

import numpy as np

# Nombre corto de cada variable original, para escribir las preguntas de los árboles
ETIQUETAS = {
    "CONDICION": "Condición del caso", "ACUDE_SOLA": "La víctima acude sola", "INFORMANTE": "Informa la misma víctima",
    "FORMA_INGRESO": "Forma de ingreso", "VICTIMA_PERUANA": "Víctima peruana", "VICTIMA_CUENTA_DNI": "Víctima con DNI",
    "VICTIMA_EXTRANJERA": "Víctima extranjera", "VICTIMA_PAIS_EXTRANJERO": "País de la víctima extranjera",
    "VICTIMA_CARNE_EXTRANJERIA": "Víctima con carné de extranjería", "VICTIMA_NINGUNA_SIT_MIGR": "Víctima sin situación migratoria especial",
    "VICTIMA_OTRA_SIT_MIGR": "Víctima con otra situación migratoria",
    "EDAD_VICTIMA": "Edad de la víctima", "VICTIMA_GESTANDO": "Víctima gestando",
    "HIJAS_VIVAS_0_17": "Hijas de 0 a 17 años", "HIJOS_VIVOS_0_17": "Hijos de 0 a 17 años",
    "HIJAS_VIVAS_18_MAS": "Hijas de 18 años o más", "HIJOS_VIVOS_18_MAS": "Hijos de 18 años o más",
    "LENGUA_MATERNA_VICTIMA": "Lengua materna de la víctima", "ETNIA_VICTIMA": "Etnia de la víctima",
    "DPTO_DOMICILIO": "Departamento del domicilio", "AREA_RESIDENCIA_DOMICILIO": "Área de residencia",
    "ESTADO_CIVIL_VICTIMA": "Estado civil de la víctima", "NIVEL_EDUCATIVO_VICTIMA": "Nivel educativo de la víctima",
    "ESTUDIA": "La víctima estudia", "LUGAR_ESTUDIA": "Lugar donde estudia", "TIPO_GESTION_ESTUDIA": "Gestión del centro de estudios",
    "TRABAJA_VICTIMA": "La víctima trabaja", "OCUPACION_VICTIMA": "Ocupación de la víctima",
    "SIS_SEGURO": "Seguro SIS", "ESSALUD_SEGURO": "Seguro EsSalud", "PRIVADO_SEGURO": "Seguro privado", "PNP_SEGURO": "Seguro PNP",
    "NINGUN_SEGURO": "Sin seguro", "DISCAPACIDAD_VICTIMA": "Víctima con discapacidad",
    "AGRESOR_PERUANO": "Agresor peruano", "AGRESOR_CUENTA_DNI": "Agresor con DNI", "AGRESOR_EXTRANJERO": "Agresor extranjero",
    "AGRESOR_PAIS_EXTRANJERO": "País del agresor extranjero", "AGRESOR_CARNE_EXTRANJERIA": "Agresor con carné de extranjería",
    "AGRESOR_NINGUNA_SIT_MIGR": "Agresor sin situación migratoria especial", "AGRESOR_OTRA_SIT_MIGR": "Agresor con otra situación migratoria",
    "VINCULO_AGRESOR_VICTIMA": "Tipo de vínculo", "VINCULO_PAREJA": "Vínculo de pareja", "VINCULO_FAMILIAR": "Vínculo familiar",
    "SIN_VINCULO": "Relación sin vínculo", "AGRESOR_VIVE_CASA_VICTIMA": "El agresor vive en la casa",
    "AGRESOR_AREA_RESIDENCIA_DOMICILIO": "Área de residencia del agresor", "EDAD_AGRESOR": "Edad del agresor",
    "SEXO_AGRESOR": "Sexo del agresor", "NIVEL_EDUCATIVO_AGRESOR": "Nivel educativo del agresor",
    "TRABAJA_AGRESOR": "El agresor trabaja", "OCUPACION_AGRESOR": "Ocupación del agresor",
    "DISCAPACIDAD_AGRESOR": "Agresor con discapacidad", "PRIMERA_VEZ_AGREDE": "Es la primera agresión",
    "FRECUENCIA_AGREDE": "Frecuencia de las agresiones", "ESTADO_AGRESOR_U_A": "Agresor en la última agresión",
    "ESTADO_AGRESOR_G": "Estado habitual del agresor", "ESTADO_VICTIMA_U_A": "Víctima en la última agresión",
    "ESTADO_VICTIMA_G": "Estado habitual de la víctima", "TRATAMIENTO_PSICOLOGICO": "Tratamiento psicológico previo",
    "TRATAMIENTO_PSIQUIATRICO": "Tratamiento psiquiátrico previo", "ATENCION_MEDICA": "Atención médica previa",
    "NINGUN_TRATAMIENTO": "Sin tratamiento previo", "CONTINUA_RECIBIENDO_TRATAMIENTO": "Continúa en tratamiento",
    "ANTECEDENTE_DESAPARICION": "Antecedente de desaparición", "FACTOR_AGRESOR_CONSUMO_ALCOHOL": "El agresor consume alcohol",
    "FACTOR_AGRESOR_CONSUME_DROGA": "El agresor consume drogas", "FACTOR_VICTIMA_DISCAPACIDAD": "Factor de riesgo: discapacidad",
    "VINCULO_AFECTIVO_FAMILIA": "Cuenta con su familia", "VINCULO_AFECTIVO_AMIGOS": "Cuenta con amistades",
    "VINCULO_AFECTIVO_VECINOS": "Cuenta con vecinos", "VINCULO_AFECTIVO_ORGANIZACIONES_CIVICAS": "Cuenta con organizaciones",
    "VINCULO_AFECTIVO_OTRO": "Cuenta con otro apoyo", "VINCULO_AFECTIVO_NINGUNO": "No cuenta con ningún apoyo",
    "INTERPUSO_DENUNCIA": "Ya presentó una denuncia", "CUENTA_MEDIDAS_PROTECCION": "Tiene medidas de protección",
    "CUENTA_MEDIDAS_CAUTELARES": "Tiene medidas cautelares", "REDES_FAM_SOC": "Tiene redes familiares o sociales",
    "MES_INGRESO": "Mes de ingreso", "DIA_SEMANA_INGRESO": "Día de la semana de ingreso",
}
UNIDADES = {"EDAD_VICTIMA": " años", "EDAD_AGRESOR": " años"}
DIAS = ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"]
# Códigos de departamento del INEI (UBIGEO), como vienen en la base del CEM
DEPARTAMENTOS = {1: "Amazonas", 2: "Áncash", 3: "Apurímac", 4: "Arequipa", 5: "Ayacucho", 6: "Cajamarca", 7: "Callao",
                 8: "Cusco", 9: "Huancavelica", 10: "Huánuco", 11: "Ica", 12: "Junín", 13: "La Libertad",
                 14: "Lambayeque", 15: "Lima", 16: "Loreto", 17: "Madre de Dios", 18: "Moquegua", 19: "Pasco",
                 20: "Piura", 21: "Puno", 22: "San Martín", 23: "Tacna", 24: "Tumbes", 25: "Ucayali", 99: "sin dato"}
# Valores largos que se acortan en las preguntas
VALORES = {"Vínculo relacional de pareja": "pareja", "Vínculo relacional familiar": "familiar",
           "Sin vínculo relacional de pareja ni familiar": "sin vínculo de pareja ni familiar",
           "Esporádicamente, va de vez en cuando": "a veces"}
MESES = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto", "septiembre", "octubre",
         "noviembre", "diciembre"]


class Bosque:
    """Separa el modelo en preprocesamiento y bosque, y guarda lo necesario para traducir las preguntas."""

    def __init__(self, modelo, clases):
        self.prep = modelo.named_steps["prep"]
        self.rf = modelo.named_steps["modelo"]
        self.clases = list(clases)
        self.orden = [list(self.rf.classes_).index(c) for c in self.clases]   # del orden del modelo al de la página
        ct = self.prep.named_steps["columnas"]
        num, cat = list(ct.transformers_[0][2]), list(ct.transformers_[1][2])
        onehot = ct.named_transformers_["cat"].named_steps["onehot"]
        escala = ct.named_transformers_["num"].named_steps["escalar"]
        self.variables = []   # (columna original, categoría o None si es numérica)
        for c in num:
            self.variables.append((c, None))
        # Las columnas one-hot salen en el mismo orden que las variables; cada variable aporta sus categorías
        # frecuentes y, si agrupó alguna, una columna más para las poco frecuentes.
        nombres = iter(onehot.get_feature_names_out(cat))
        for c, categorias, raras in zip(cat, onehot.categories_, onehot.infrequent_categories_):
            n_salida = len(categorias) - (0 if raras is None else len(raras) - 1)
            for _ in range(n_salida):
                n = next(nombres)
                assert n.startswith(c + "_"), (c, n)
                self.variables.append((c, n[len(c) + 1:]))
        assert len(self.variables) == self.rf.n_features_in_
        self.media = dict(zip(num, escala.mean_))
        self.escala = dict(zip(num, escala.scale_))

    def transformar(self, filas_df):
        xt = self.prep.transform(filas_df)
        xt = xt.toarray() if hasattr(xt, "toarray") else xt   # el one-hot puede devolver una matriz dispersa
        return np.asarray(xt, dtype=np.float32)

    def pregunta(self, i_var, umbral):
        """Texto de la pregunta de un nodo, y la respuesta que corresponde a cada rama (izquierda = valor <= umbral)."""
        col, cat = self.variables[i_var]
        nombre = ETIQUETAS.get(col, col.replace("_", " ").capitalize())
        if cat is None:   # numérica: el umbral está escalado; se devuelve a la unidad original
            real = umbral * self.escala[col] + self.media[col]
            entero = math.floor(real)   # todas las numéricas son enteras: x <= real equivale a x <= piso(real)
            if col == "DIA_SEMANA_INGRESO":
                hasta = max(0, min(6, entero))
                texto = f"¿{nombre}: {DIAS[0]}?" if hasta == 0 else f"¿{nombre}: de {DIAS[0]} a {DIAS[hasta]}?"
            elif col == "MES_INGRESO":
                hasta = max(1, min(12, entero))
                texto = f"¿{nombre}: {MESES[0]}?" if hasta == 1 else f"¿{nombre}: de {MESES[0]} a {MESES[hasta - 1]}?"
            elif col in UNIDADES:   # edades
                texto = (f"¿{nombre}: menos de 1 año?" if entero < 1 else
                         f"¿{nombre}: 1 año?" if entero == 1 else f"¿{nombre}: {entero} años o menos?")
            else:                   # número de hijos o hijas
                texto = f"¿{nombre}: ninguno?" if entero < 1 else f"¿{nombre}: {entero} o menos?"
            return {"texto": texto, "izq": "Sí", "der": "No"}
        if cat == "No marcado":
            texto = f"¿«{nombre}» está vacío o sin marcar?"
        elif cat == "infrequent_sklearn":
            texto = f"¿«{nombre}» es una opción poco frecuente?"
        elif cat in ("Si", "No"):
            texto = f"¿«{nombre}» está marcado «{'Sí' if cat == 'Si' else 'No'}»?"
        elif col == "DPTO_DOMICILIO":
            texto = f"¿{nombre}: {DEPARTAMENTOS.get(int(cat), cat)}?"
        else:
            texto = f"¿{nombre}: {VALORES.get(cat, cat)}?"
        return {"texto": texto, "izq": "No", "der": "Sí"}   # one-hot: <= 0.5 significa que no es esa categoría

    def mezcla(self, arbol, nodo):
        v = arbol.tree_.value[nodo][0]
        v = v / v.sum()
        return [round(float(v[k]) * 100, 1) for k in self.orden]

    def votos(self, xt):
        """Probabilidades que da cada árbol al caso (fila ya transformada). El modelo final es su promedio."""
        return np.array([e.predict_proba(xt)[0][self.orden] for e in self.rf.estimators_]) * 100

    def camino(self, xt, i):
        """Preguntas que el árbol i le hace al caso, desde la raíz hasta la hoja."""
        arbol = self.rf.estimators_[i]
        t = arbol.tree_
        nodos = arbol.decision_path(xt).indices
        pasos = []
        for n in nodos:
            paso = {"casos": int(t.n_node_samples[n]), "mezcla": self.mezcla(arbol, n)}
            if t.children_left[n] != -1:   # nodo con pregunta
                p = self.pregunta(t.feature[n], t.threshold[n])
                va_izq = xt[0, t.feature[n]] <= t.threshold[n]
                paso.update(pregunta=p["texto"], respuesta=p["izq"] if va_izq else p["der"])
            pasos.append(paso)
        return {"arbol": i + 1, "pasos": pasos, "hojas": int(t.n_leaves), "profundidad": int(t.max_depth),
                "nodos": int(t.node_count)}
