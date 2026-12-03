// Lógica de la página. Streamlit llama a la función principal cada vez que Python envía datos nuevos.
// La página manda a Python dos cosas con setStateValue: las respuestas de la ficha ("respuestas") y el árbol
// elegido en «Por dentro» ("arbol"). Python devuelve en `data` la predicción, la explicación, la curva por
// edad, el voto de los 150 árboles y el camino del caso dentro del árbol elegido.
// Lo demás (cambiar de página, las pestañas, explorar los datos, el reto, la matriz de confusión) funciona
// aquí mismo, con datos que Python ya calculó.
//
// La página es un sitio de varias pantallas: cada <section class="cv-vista"> es una página y solo se ve una
// a la vez. Se cambia con el menú, con las flechas de los lados, con el teclado o deslizando el dedo.

const ESTADOS = new WeakMap()   // un estado por cada lugar donde se monta la página

const esc = (t) => String(t).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]))
const miles = (n) => String(Math.round(n)).replace(/\B(?=(\d{3})+(?!\d))/g, " ")
const pct = (v) => `${Number(v).toFixed(1)} %`
const pct0 = (v) => `${Math.round(v)} %`
const minus = (t) => t.toLowerCase()
const sinMovimiento = () => window.matchMedia("(prefers-reduced-motion: reduce)").matches
const indiceMayor = (lista) => lista.indexOf(Math.max(...lista))

// Nombre de cada respuesta de la ficha, para describir las diferencias entre dos casos
const CAMPOS = [
  ["edad_v", "Edad de la víctima"], ["informante", "Quién informa"], ["estudia", "Estudia"], ["acude", "Acude sola"],
  ["sexo_a", "Sexo del agresor"], ["edad_a", "Edad del agresor"], ["estado_ua", "Agresor en la última agresión"],
  ["vinculo", "Tipo de vínculo"], ["detalle", "Detalle del vínculo"], ["vive", "Vive en la casa"],
  ["primera", "Primera agresión"], ["frecuencia", "Frecuencia"], ["estado_g", "Estado habitual del agresor"],
]

export default function (componente) {
  const { data, parentElement, setStateValue } = componente
  const raiz = parentElement.querySelector("#cv-raiz")
  if (!raiz || !data) return

  let e = ESTADOS.get(parentElement)
  const nuevo = !e
  if (nuevo) {
    e = { respuestas: null, pendiente: null, reloj: null, arbolPedido: null, ordenVotos: "arbol", caminoAbierto: false,
          fijado: null, variable: 0, modo: "pct", celda: "1-0" }
    ESTADOS.set(parentElement, e)
  }
  e.enviar = setStateValue
  e.data = data
  if (nuevo) prepararUnaVez(raiz, data, e)

  // Si hay un envío pendiente más nuevo que estos datos, se espera a que llegue su respuesta
  const recibidas = firma(data.respuestas, data)
  if (e.pendiente !== null && e.pendiente !== recibidas) return
  e.pendiente = null
  e.respuestas = { ...data.respuestas }
  if (e.arbolPedido === data.arbol) e.arbolPedido = null
  pintarFicha(raiz, data, e)
  pintarResultado(raiz, data, e)
  pintarComparacion(raiz, data, e)
  pintarDentro(raiz, data, e)
  raiz.querySelector("#cv-lectura").classList.remove("cv-esperando")
  raiz.querySelector("#cv-dentro").classList.remove("cv-esperando")
}

// Texto que identifica un conjunto de respuestas (mismo orden de claves siempre)
function firma(r, data) {
  return JSON.stringify(Object.keys(data.tipico).map((k) => r[k]))
}

// ------------------------------------------------------------------ cambios de la persona
function cambiar(raiz, e, cambios, reemplazar = false) {
  e.respuestas = reemplazar ? { ...cambios } : { ...e.respuestas, ...cambios }
  e.pendiente = firma(e.respuestas, e.data)
  pintarFicha(raiz, e.data, e)
  raiz.querySelector("#cv-lectura").classList.add("cv-esperando")
  raiz.querySelector("#cv-dentro").classList.add("cv-esperando")
  clearTimeout(e.reloj)
  e.reloj = setTimeout(() => e.enviar("respuestas", { ...e.respuestas }), 140)   // pequeña espera para no enviar cada tecla
}

function elegirArbol(raiz, e, n) {
  const total = e.data.resultado.votos.length
  n = ((n - 1 + total) % total) + 1
  if (n === (e.arbolPedido ?? e.data.arbol)) return
  e.arbolPedido = n
  e.caminoAbierto = false
  raiz.querySelector("#cv-arbol").classList.add("cv-esperando")
  pintarBosque(raiz, e.data, e)
  e.enviar("arbol", n)
}

// ------------------------------------------------------------------ animaciones al llegar a cada parte
// Cada función se ejecuta una vez, cuando su elemento entra en pantalla (o enseguida si no hay animaciones).
function alVer(e, el, fn) {
  if (!el) return
  if (sinMovimiento() || !("IntersectionObserver" in window)) { fn(); return }
  if (!e.observadorVer) {
    e.alVer = new Map()
    e.observadorVer = new IntersectionObserver((entradas) => {
      entradas.forEach((en) => {
        if (!en.isIntersecting) return
        const accion = e.alVer.get(en.target)
        e.observadorVer.unobserve(en.target)
        e.alVer.delete(en.target)
        accion?.()
      })
    }, { threshold: 0.2 })
  }
  e.alVer.set(el, fn)
  e.observadorVer.observe(el)
}

function contar(el, final, formato, ms = 1100) {
  if (sinMovimiento()) { el.textContent = formato(final); return }
  const inicio = performance.now()
  const paso = (t) => {
    const x = Math.min(1, (t - inicio) / ms)
    el.textContent = formato(final * (1 - Math.pow(1 - x, 3)))
    if (x < 1) requestAnimationFrame(paso)
  }
  requestAnimationFrame(paso)
}

// ------------------------------------------------------------------ lo que se arma una sola vez
function prepararUnaVez(raiz, data, e) {
  const info = data.info

  // Cifras dentro de los textos
  raiz.querySelectorAll("[data-n]").forEach((el) => { el.textContent = miles(info[el.dataset.n]) })

  pintarMosaico(raiz, data)

  // Controles de la ficha
  raiz.querySelectorAll(".cv-segmento").forEach((grupo) => {
    grupo.innerHTML = data.opciones[grupo.dataset.clave]
      .map((o) => `<button type="button" data-valor="${esc(o.valor)}" aria-pressed="false">${esc(o.texto)}</button>`).join("")
  })
  raiz.querySelectorAll("select[data-clave]").forEach((sel) => {
    if (sel.dataset.clave !== "detalle") sel.innerHTML = opcionesHtml(data.opciones[sel.dataset.clave])
  })
  raiz.querySelectorAll('input[type="range"]').forEach((r) => {
    [r.min, r.max] = data.edades[r.dataset.clave]
  })
  raiz.querySelector("#cv-ejemplos").innerHTML = data.ejemplos
    .map((ej, i) => `<button type="button" data-ejemplo="${i}" aria-pressed="false">${esc(ej.nombre)}</button>`).join("") +
    `<button type="button" class="cv-tipico" data-ejemplo="-1" aria-pressed="false" title="Las respuestas más frecuentes en los datos">Caso típico</button>`

  // Un solo manejador por tipo de evento (se asignan, no se acumulan)
  const ficha = raiz.querySelector("#cv-ficha")
  ficha.onsubmit = (ev) => ev.preventDefault()
  raiz.onclick = (ev) => alHacerClic(raiz, e, ev)
  ficha.onchange = (ev) => {
    const sel = ev.target.closest("select[data-clave]")
    if (!sel) return
    const clave = sel.dataset.clave === "detalle" ? e.data.detalle[e.respuestas.vinculo] : sel.dataset.clave
    cambiar(raiz, e, { [clave]: sel.value })
  }
  ficha.oninput = (ev) => {
    const rango = ev.target.closest('input[type="range"]')
    if (rango) cambiar(raiz, e, { [rango.dataset.clave]: Number(rango.value) })
  }

  prepararObservadores(raiz, e)
  prepararExplorar(raiz, data, e)

  // Secciones que no cambian
  pintarCifras(raiz, info, e)
  pintarMatriz(raiz, data, e)
  pintarPorClase(raiz, info)
  raiz.querySelector("#cv-modelos").innerHTML = filas(info.comparacion.map((m) => ({
    nombre: m.modelo, valor: m.f1_macro, texto: m.f1_macro.toFixed(3), suave: !m.modelo.startsWith("Random") })), 1, "10.5rem") +
    `<p class="cv-nota">«Dummy» es la línea base: responde siempre el tipo más frecuente, sin aprender nada. ` +
    `Tras ajustar sus hiperparámetros, el Random Forest subió a ${info.f1_macro_cv.toFixed(3)} en validación cruzada ` +
    `y obtuvo ${info.prueba.f1_macro.toFixed(3)} en la prueba final. Que las dos cifras se parezcan indica que no memorizó ` +
    `los casos de entrenamiento.</p>`
  const maxImp = Math.max(...info.importancia.map((v) => v.caida))
  raiz.querySelector("#cv-importancia").innerHTML = filas(info.importancia.map((v) => ({
    nombre: v.variable, valor: v.caida, texto: v.caida.toFixed(3) })), maxImp, "13.5rem")
  raiz.querySelectorAll(".cv-grafico").forEach((g) => alVer(e, g, () => g.classList.add("cv-visto")))

  prepararCurva(raiz, e)
  prepararReto(raiz, data, e)
  prepararVistas(raiz, e)
}

function alHacerClic(raiz, e, ev) {
  const t = ev.target
  const ir = t.closest("[data-ir]")
  if (ir) {   // lleva a una página, o a una parte de ella
    ev.preventDefault()
    const destino = raiz.querySelector("#" + ir.dataset.ir)
    if (destino) irA(raiz, e, e.vistas.indexOf(destino.closest(".cv-vista")), destino)
    return
  }
  const vista = t.closest("[data-vista]")
  if (vista) { irA(raiz, e, Number(vista.dataset.vista)); return }
  const moverVista = t.closest("[data-vista-mover]")
  if (moverVista) { irA(raiz, e, e.vista + Number(moverVista.dataset.vistaMover)); return }
  const pestana = t.closest("[data-pestana]")
  if (pestana) { abrirPestana(raiz, pestana.dataset.grupo, pestana.dataset.pestana); return }
  const ejemplo = t.closest("[data-ejemplo]")
  if (ejemplo) {
    const i = Number(ejemplo.dataset.ejemplo)
    cambiar(raiz, e, { ...e.data.tipico, ...(i >= 0 ? e.data.ejemplos[i].cambios : {}) }, true)
    return
  }
  const boton = t.closest(".cv-segmento button")
  if (boton) { cambiar(raiz, e, { [boton.parentElement.dataset.clave]: boton.dataset.valor }); return }

  if (t.closest("#cv-fijar")) {
    e.fijado = e.fijado ? null : { respuestas: { ...e.respuestas }, resultado: e.data.resultado }
    pintarComparacion(raiz, e.data, e)
    return
  }
  const variable = t.closest("[data-variable]")
  if (variable) { e.variable = Number(variable.dataset.variable); pintarExplorar(raiz, e.data, e); return }
  const modo = t.closest("[data-modo]")
  if (modo) { e.modo = modo.dataset.modo; pintarExplorar(raiz, e.data, e); return }

  const orden = t.closest("[data-orden]")
  if (orden) { e.ordenVotos = orden.dataset.orden; pintarBosque(raiz, e.data, e); return }
  const arbol = t.closest("[data-arbol]")
  if (arbol) { elegirArbol(raiz, e, Number(arbol.dataset.arbol)); return }
  const mover = t.closest("[data-arbol-mover]")
  if (mover) {
    const actual = e.arbolPedido ?? e.data.arbol
    const total = e.data.resultado.votos.length
    let n = actual + Number(mover.dataset.arbolMover)
    if (mover.dataset.arbolMover === "azar") do { n = 1 + Math.floor(Math.random() * total) } while (n === actual)
    elegirArbol(raiz, e, n)
    return
  }
  if (t.closest("#cv-abrir-camino")) { e.caminoAbierto = true; pintarCamino(raiz, e.data, e); return }

  const celda = t.closest("[data-celda]")
  if (celda) { e.celda = celda.dataset.celda; pintarMatriz(raiz, e.data, e); return }

  const adivina = t.closest("[data-adivina]")
  if (adivina) { responderReto(raiz, e, adivina.dataset.adivina); return }
  if (t.closest("#cv-reto-siguiente")) { siguienteReto(raiz, e); return }
  if (t.closest("#cv-reto-otra")) { nuevaRonda(raiz, e); return }
}

// En celular el resultado queda debajo de la ficha: mientras se responde, una barra fija muestra el tipo
// estimado y lleva al resultado.
function prepararObservadores(raiz, e) {
  if (!("IntersectionObserver" in window)) return
  const ficha = raiz.querySelector("#cv-ficha")
  const lectura = raiz.querySelector("#cv-lectura")
  const resumen = raiz.querySelector("#cv-resumen")
  const visto = { ficha: false, lectura: false }
  const vigia = new IntersectionObserver((entradas) => {
    entradas.forEach((en) => { visto[en.target === ficha ? "ficha" : "lectura"] = en.isIntersecting })
    resumen.hidden = !(visto.ficha && !visto.lectura)
  }, { threshold: 0.02 })
  vigia.observe(ficha)
  vigia.observe(lectura)
}

// ------------------------------------------------------------------ páginas
function prepararVistas(raiz, e) {
  e.vistas = [...raiz.querySelectorAll(".cv-vista")]
  e.vista = 0
  const titulos = e.vistas.map((v) => v.dataset.titulo)
  const ultima = e.vistas.length - 1
  e.vistas.forEach((v, i) => {
    v.hidden = i !== 0
    v.tabIndex = -1
    if (i === 0) return   // el inicio ya tiene sus accesos
    const anterior = `<button type="button" class="cv-boton cv-boton-linea" data-vista="${i - 1}">Anterior: ${esc(titulos[i - 1])}</button>`
    const siguiente = i < ultima
      ? `<button type="button" class="cv-boton cv-boton-lleno" data-vista="${i + 1}">Siguiente: ${esc(titulos[i + 1])}</button>`
      : `<button type="button" class="cv-boton cv-boton-lleno" data-vista="0">Volver al inicio</button>`
    v.insertAdjacentHTML("beforeend", `<nav class="cv-sigue" aria-label="Cambiar de página">${anterior}${siguiente}</nav>`)
  })

  // Teclado: flechas izquierda y derecha (salvo dentro de un control que ya las usa)
  if (window.__cvTeclas) window.removeEventListener("keydown", window.__cvTeclas)
  window.__cvTeclas = (ev) => {
    if (ev.altKey || ev.ctrlKey || ev.metaKey || ev.target.closest?.("input, select, textarea")) return
    if (ev.key === "ArrowRight") { ev.preventDefault(); irA(raiz, e, e.vista + 1) }
    else if (ev.key === "ArrowLeft") { ev.preventDefault(); irA(raiz, e, e.vista - 1) }
  }
  window.addEventListener("keydown", window.__cvTeclas)

  // Pantallas táctiles: deslizar el dedo hacia los lados
  const escenario = raiz.querySelector("#cv-escenario")
  let inicio = null
  escenario.ontouchstart = (ev) => {
    const d = ev.touches[0]
    inicio = ev.touches.length === 1 && !usaGestoHorizontal(ev.target, escenario) ? { x: d.clientX, y: d.clientY, t: Date.now() } : null
  }
  escenario.ontouchend = (ev) => {
    if (!inicio) return
    const d = ev.changedTouches[0]
    const dx = d.clientX - inicio.x
    const dy = d.clientY - inicio.y
    if (Math.abs(dx) > 70 && Math.abs(dx) > 2.2 * Math.abs(dy) && Date.now() - inicio.t < 700) irA(raiz, e, e.vista + (dx < 0 ? 1 : -1))
    inicio = null
  }
  pintarMenu(raiz, e)
}

// Controles que ya usan el movimiento horizontal del dedo (deslizadores, la curva, zonas con desplazamiento)
function usaGestoHorizontal(el, tope) {
  for (; el && el !== tope; el = el.parentElement) {
    if (el.matches('input[type="range"], select, .cv-curva-caja, .cv-enlaces')) return true
    if (el.scrollWidth > el.clientWidth + 4 && /auto|scroll/.test(getComputedStyle(el).overflowX)) return true
  }
  return false
}

function irA(raiz, e, i, destino) {
  i = Math.max(0, Math.min(e.vistas.length - 1, i))
  const previa = e.vista
  if (i !== previa) {
    const sentido = i > previa ? 1 : -1
    const sale = e.vistas[previa]
    const entra = e.vistas[i]
    e.vista = i
    e.animaciones?.forEach((a) => a.cancel())
    e.vistas.forEach((v, k) => { v.hidden = !(k === previa || k === i); v.classList.toggle("cv-encima", k === i) })
    entra.scrollTop = 0
    const terminar = () => {
      e.vistas.forEach((v, k) => { v.hidden = k !== e.vista; v.classList.remove("cv-encima") })
      e.animaciones?.forEach((a) => a.cancel())
      e.animaciones = null
    }
    if (!sinMovimiento() && entra.animate) {   // la página nueva entra desde el lado hacia el que se avanza
      const a1 = sale.animate([{ transform: "none", opacity: 1 }, { transform: `translateX(${-sentido * 14}%)`, opacity: 0 }],
        { duration: 300, easing: "ease-in", fill: "forwards" })
      const a2 = entra.animate([{ transform: `translateX(${sentido * 100}%)` }, { transform: "none" }],
        { duration: 420, easing: "cubic-bezier(.2,.8,.2,1)" })
      e.animaciones = [a1, a2]
      a2.onfinish = terminar
    } else terminar()
    pintarMenu(raiz, e)
    entra.focus({ preventScroll: true })
  }
  if (destino && destino !== e.vistas[i]) {
    destino.scrollIntoView({ behavior: i === previa && !sinMovimiento() ? "smooth" : "auto", block: "start" })
  }
}

function pintarMenu(raiz, e) {
  const i = e.vista
  const ultima = e.vistas.length - 1
  const id = e.vistas[i].id
  const enlaces = raiz.querySelector("#cv-enlaces")
  enlaces.querySelectorAll("a").forEach((a) => {
    const activo = a.dataset.ir === id
    a.toggleAttribute("aria-current", activo)
    if (activo && enlaces.scrollWidth > enlaces.clientWidth) {   // en celular el menú se desplaza: deja a la vista la página actual
      enlaces.scrollTo({ left: a.offsetLeft - (enlaces.clientWidth - a.offsetWidth) / 2, behavior: sinMovimiento() ? "auto" : "smooth" })
    }
  })
  raiz.querySelector("#cv-progreso").style.width = `${((i + 1) / e.vistas.length) * 100}%`
  raiz.querySelectorAll("[data-vista-mover]").forEach((b) => {
    const paso = Number(b.dataset.vistaMover)
    const k = i + paso
    const hay = k >= 0 && k <= ultima
    if (b.classList.contains("cv-lado")) b.hidden = !hay
    else b.disabled = !hay
    if (hay) {
      const texto = `${paso > 0 ? "Página siguiente" : "Página anterior"}: ${e.vistas[k].dataset.titulo}`
      b.title = texto
      b.setAttribute("aria-label", texto)
    }
  })
}

function abrirPestana(raiz, grupo, id) {
  raiz.querySelectorAll(`[data-pestana][data-grupo="${grupo}"]`).forEach((b) => b.setAttribute("aria-selected", String(b.dataset.pestana === id)))
  raiz.querySelectorAll(`[data-panel][data-grupo="${grupo}"]`).forEach((p) => { p.hidden = p.dataset.panel !== id })
}

const opcionesHtml = (lista) => lista.map((o) => `<option value="${esc(o.valor)}">${esc(o.texto)}</option>`).join("")

// Barras horizontales simples: una fila por elemento, del mismo color. Crecen al llegar a pantalla.
function filas(lista, maximo, columna) {
  return `<div class="cv-filas" style="--col:${columna}">` + lista.map((f) =>
    `<div class="cv-fila" title="${esc(f.nombre)}: ${esc(f.texto)}"><span class="cv-fila-nombre">${esc(f.nombre)}</span>` +
    `<span class="cv-pista${f.suave ? " cv-suave" : ""}"><i class="cv-crece" style="--w:${(f.valor / maximo * 100).toFixed(1)}%"></i></span>` +
    `<span class="cv-valor">${esc(f.texto)}</span></div>`).join("") + "</div>"
}

// ------------------------------------------------------------------ portada: un cuadro por cada ~470 casos
function pintarMosaico(raiz, data) {
  const clases = data.info.clases
  const conteos = clases.map((c) => data.conteos.estudio[c])
  const total = conteos.reduce((a, b) => a + b, 0)
  const N = 300
  // Cuadros por clase con el método del mayor resto, para que sumen exactamente N
  const exactos = conteos.map((n) => (n / total) * N)
  const cuadros = exactos.map(Math.floor)
  exactos.map((x, i) => [x - Math.floor(x), i]).sort((a, b) => b[0] - a[0])
    .slice(0, N - cuadros.reduce((a, b) => a + b, 0)).forEach(([, i]) => { cuadros[i] += 1 })
  let html = ""
  cuadros.forEach((n, i) => {
    for (let k = 0; k < n; k++) html += `<i class="cv-c${i}" style="--d:${Math.round(Math.random() * 900)}ms"></i>`
  })
  const mosaico = raiz.querySelector("#cv-mosaico")
  mosaico.innerHTML = html
  mosaico.setAttribute("aria-label", "Casos del estudio por tipo de violencia: " +
    clases.map((c, i) => `${minus(c)} ${miles(conteos[i])} (${pct(conteos[i] / total * 100)})`).join(", "))
  raiz.querySelector("#cv-por-cuadro").textContent = miles(total / N)
  raiz.querySelector("#cv-mosaico-leyenda").innerHTML = clases.map((c, i) =>
    `<li><i class="cv-punto cv-c${i}"></i><b>${esc(c)}</b><span>${miles(conteos[i])} · ${pct(conteos[i] / total * 100)}</span></li>`).join("")
}

// ------------------------------------------------------------------ explorar los datos
function prepararExplorar(raiz, data, e) {
  raiz.querySelector("#cv-variables").innerHTML = data.exploracion
    .map((v, i) => `<button type="button" data-variable="${i}" aria-pressed="false">${esc(v.variable)}</button>`).join("")
  pintarExplorar(raiz, data, e)
}

function pintarExplorar(raiz, data, e) {
  const v = data.exploracion[e.variable]
  const clases = data.info.clases
  raiz.querySelectorAll("[data-variable]").forEach((b) => b.setAttribute("aria-pressed", String(Number(b.dataset.variable) === e.variable)))
  raiz.querySelectorAll("[data-modo]").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.modo === e.modo)))
  raiz.querySelector("#cv-exp-titulo").textContent = v.variable

  const todos = clases.map((_, k) => v.categorias.reduce((s, c) => s + c.conteos[k], 0))
  const filasExp = [{ nombre: "Todos", conteos: todos, todos: true }, ...v.categorias]
  const maxN = Math.max(...v.categorias.map((c) => c.conteos.reduce((a, b) => a + b, 0)))
  const angosto = window.innerWidth < 640   // en pantallas chicas solo se rotulan los tramos anchos
  raiz.querySelector("#cv-exp-barras").innerHTML = filasExp.map((f) => {
    const n = f.conteos.reduce((a, b) => a + b, 0)
    const largo = e.modo === "pct" || f.todos ? 100 : (n / maxN) * 100
    const tramos = f.conteos.map((c, k) => {
      const p = (c / n) * 100
      const texto = e.modo === "pct" ? pct0(p) : miles(c)
      const cabe = e.modo === "pct" ? p >= (angosto ? 23 : 9) : (c / maxN) * 100 >= (angosto ? 24 : 11)
      return `<span class="cv-c${k}" style="flex:${c} 1 0" title="${esc(f.nombre)} · ${esc(clases[k])}: ${miles(c)} casos (${pct(p)})">${cabe ? texto : ""}</span>`
    }).join("")
    return `<div class="cv-exp-fila${f.todos ? " cv-exp-todos" : ""}"><span class="cv-exp-nombre">${esc(f.nombre)}</span>` +
      `<div class="cv-exp-pista"><div class="cv-tramos" style="width:${largo.toFixed(1)}%">${tramos}</div></div>` +
      `<span class="cv-exp-n">${miles(n)}</span></div>`
  }).join("")

  // Hallazgo: la categoría en la que un tipo se aleja más de su proporción general (con suficientes casos)
  const total = todos.reduce((a, b) => a + b, 0)
  let mejor = null
  v.categorias.forEach((c) => {
    const n = c.conteos.reduce((a, b) => a + b, 0)
    if (n < 300) return
    c.conteos.forEach((x, k) => {
      const dif = x / n - todos[k] / total
      if (!mejor || dif > mejor.dif) mejor = { dif, k, c: c.nombre, p: (x / n) * 100, base: (todos[k] / total) * 100 }
    })
  })
  raiz.querySelector("#cv-exp-hallazgo").innerHTML = mejor && mejor.dif > 0.03
    ? `<b>Lo que más destaca:</b> la violencia ${esc(minus(clases[mejor.k]))} llega a <b>${pct0(mejor.p)}</b> en «${esc(mejor.c)}», ` +
      `frente a ${pct0(mejor.base)} en el conjunto de esta variable.`
    : `<b>Lo que más destaca:</b> en esta variable los tres tipos se reparten de forma parecida en todas las categorías.`
  raiz.querySelector("#cv-exp-nota").textContent = [v.nota, `Total: ${miles(total)} casos. La primera fila suma todas las categorías.`]
    .filter(Boolean).join(" ")
}

// ------------------------------------------------------------------ cifras y matriz de confusión
function pintarCifras(raiz, info, e) {
  const cifras = [
    ["F1-macro del modelo", info.prueba.f1_macro, (v) => v.toFixed(3), "De 0 a 1; promedia los tres tipos por igual"],
    ["F1-macro sin aprender nada", info.f1_base, (v) => v.toFixed(3), "Responder siempre el tipo más frecuente"],
    ["Exactitud", info.prueba.accuracy * 100, (v) => `${v.toFixed(1)} %`, "Casos de prueba en los que acierta"],
    ["Casos de prueba", info.n_prueba, miles, "No se usaron para entrenar"],
  ]
  const caja = raiz.querySelector("#cv-cifras")
  caja.innerHTML = cifras.map(([t, v, f, n]) => `<div><dt>${esc(t)}</dt><dd>${esc(f(v))}</dd><small>${esc(n)}</small></div>`).join("")
  alVer(e, caja, () => caja.querySelectorAll("dd").forEach((dd, i) => contar(dd, cifras[i][1], cifras[i][2])))
}

function pintarMatriz(raiz, data, e) {
  const m = data.conteos.matriz
  const clases = data.info.clases
  const fila = m.map((r) => r.reduce((a, b) => a + b, 0))
  let html = `<span class="cv-matriz-esquina">Real ↓ · Predicho →</span>` + clases.map((c, j) =>
    `<span class="cv-matriz-col"><i class="cv-punto cv-c${j}"></i>${esc(c)}</span>`).join("")
  clases.forEach((real, i) => {
    html += `<span class="cv-matriz-fila"><i class="cv-punto cv-c${i}"></i>${esc(real)}</span>`
    clases.forEach((pred, j) => {
      const p = (m[i][j] / fila[i]) * 100
      const clave = `${i}-${j}`
      html += `<button type="button" class="cv-celda${i === j ? " cv-diagonal" : ""}" data-celda="${clave}" aria-pressed="${clave === e.celda}" ` +
        `style="--p:${Math.round(6 + p * 0.55)}%" ` +
        `aria-label="Real ${esc(minus(real))}, predicho ${esc(minus(pred))}: ${miles(m[i][j])} casos, ${pct0(p)} de la fila">` +
        `<b>${miles(m[i][j])}</b><small>${pct0(p)}</small></button>`
    })
  })
  raiz.querySelector("#cv-matriz").innerHTML = html

  const [i, j] = e.celda.split("-").map(Number)
  const n = m[i][j]
  const p = (n / fila[i]) * 100
  const real = minus(clases[i])
  const pred = minus(clases[j])
  let titulo, texto
  if (i === j) {
    const predichos = m.reduce((s, r) => s + r[j], 0)
    titulo = `Aciertos en violencia ${real}`
    texto = `De los ${miles(fila[i])} casos reales de violencia ${real}, el modelo acertó ${miles(n)} (${pct0(p)}). ` +
      `Y de las ${miles(predichos)} veces que predijo «${real}», acertó en ${pct0(n / predichos * 100)}.`
  } else {
    titulo = `Real ${real}, predicho ${pred}`
    texto = `${miles(n)} de los ${miles(fila[i])} casos reales de violencia ${real} (${pct0(p)}) se predijeron como ${pred}. `
    if ((i === 0 && j === 1) || (i === 1 && j === 0)) {
      texto += "Es la confusión más común: la violencia física y la psicológica suelen darse en la misma relación de pareja, " +
        "con el mismo historial de agresiones. Solo con el contexto se parecen mucho, y además la ficha registra un único tipo " +
        "aunque muchas veces ocurren los dos."
    } else if (i === 2) {
      texto += `Suelen ser casos de violencia sexual cuyo contexto se parece más al de la violencia ${pred}: por ejemplo, víctimas adultas ` +
        "agredidas por su pareja o expareja, un perfil en el que la violencia sexual es menos frecuente."
    } else {
      texto += `Suelen ser casos con un contexto típico de la violencia sexual (víctimas niñas o adolescentes, agresor familiar o ` +
        `desconocido) que en la ficha se registraron como violencia ${real}.`
    }
  }
  raiz.querySelector("#cv-celda").innerHTML = `<b>${esc(titulo)}</b><p>${esc(texto)}</p>`
}

function pintarPorClase(raiz, info) {
  const medidor = (v, i) => `<div class="cv-medidor"><span class="cv-pista"><i class="cv-c${i} cv-crece" style="--w:${(v * 100).toFixed(0)}%"></i></span>` +
    `<span class="cv-valor">${(v * 100).toFixed(0)} %</span></div>`
  raiz.querySelector("#cv-por-clase").innerHTML =
    `<table class="cv-tabla"><thead><tr><th scope="col">Tipo</th><th scope="col">Reconoce</th><th scope="col">Acierta al predecirlo</th><th scope="col">Casos</th></tr></thead><tbody>` +
    info.clases.map((c, i) => {
      const d = info.por_clase[c]
      return `<tr><th scope="row"><i class="cv-punto cv-c${i}"></i>${esc(c)}</th><td>${medidor(d.recall, i)}</td><td>${medidor(d.precision, i)}</td><td>${miles(d.casos)}</td></tr>`
    }).join("") + "</tbody></table>"
}

// ------------------------------------------------------------------ ficha
function pintarFicha(raiz, data, e) {
  const r = e.respuestas
  raiz.querySelectorAll(".cv-segmento").forEach((grupo) => {
    grupo.querySelectorAll("button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.valor === r[grupo.dataset.clave])))
  })
  const claveDetalle = data.detalle[r.vinculo]
  raiz.querySelectorAll("select[data-clave]").forEach((sel) => {
    if (sel.dataset.clave === "detalle") {
      if (sel.dataset.lista !== claveDetalle) {   // las opciones del detalle dependen del tipo de vínculo
        sel.innerHTML = opcionesHtml(data.opciones[claveDetalle])
        sel.dataset.lista = claveDetalle
      }
      if (sel.value !== r[claveDetalle]) sel.value = r[claveDetalle]
    } else if (sel.value !== r[sel.dataset.clave]) sel.value = r[sel.dataset.clave]
  })
  raiz.querySelectorAll('input[type="range"]').forEach((rango) => {
    const v = String(r[rango.dataset.clave])
    if (rango.value !== v) rango.value = v
    rango.parentElement.querySelector("output").textContent = v
  })
  // La ficha solo registra frecuencia y estado habitual cuando ya hubo agresiones antes
  raiz.querySelectorAll("[data-si-previas]").forEach((el) => { el.hidden = r.primera === "Si" })
  // Resumen del caso completo, siempre a la vista aunque la ficha esté repartida en pestañas
  raiz.querySelector("#cv-caso-resumen").innerHTML = CAMPOS
    .filter(([clave]) => !((clave === "frecuencia" || clave === "estado_g") && r.primera === "Si"))
    .map(([clave, nombre]) => `<div><dt>${esc(nombre)}</dt><dd>${esc(textoCampo(data, r, clave))}</dd></div>`).join("")
  // Marca el ejemplo que coincide con las respuestas actuales
  const actual = firma(r, data)
  raiz.querySelectorAll("[data-ejemplo]").forEach((b) => {
    const i = Number(b.dataset.ejemplo)
    const caso = { ...data.tipico, ...(i >= 0 ? data.ejemplos[i].cambios : {}) }
    b.setAttribute("aria-pressed", String(firma(caso, data) === actual))
  })
}

// Texto de una respuesta, tal como se ve en la ficha
function textoCampo(data, r, clave) {
  if (clave === "edad_v" || clave === "edad_a") return `${r[clave]} años`
  if ((clave === "frecuencia" || clave === "estado_g") && r.primera === "Si") return "—"
  const real = clave === "detalle" ? data.detalle[r.vinculo] : clave
  const valor = r[real]
  const op = data.opciones[real]?.find((o) => o.valor === valor)
  return op ? op.texto : String(valor)
}

// ------------------------------------------------------------------ resultado
function pintarResultado(raiz, data, e) {
  const res = data.resultado
  const clases = res.clases.map((c) => c.nombre)
  const prob = Object.fromEntries(res.clases.map((c) => [c.nombre, c.prob]))
  const iGana = clases.indexOf(res.ganadora)

  raiz.querySelector("#cv-veredicto-caja").style.setProperty("--clase", `var(--c${iGana})`)
  raiz.querySelector("#cv-veredicto").textContent = `Violencia ${minus(res.ganadora)}`
  raiz.querySelector("#cv-frase").innerHTML = `Probabilidad de <strong>${pct(prob[res.ganadora])}</strong>. ` +
    `La segunda opción es ${esc(minus(res.segunda))}, con ${pct(prob[res.segunda])}.`

  const resumen = raiz.querySelector("#cv-resumen")
  resumen.style.setProperty("--clase", `var(--c${iGana})`)
  raiz.querySelector("#cv-resumen-texto").textContent = `Violencia ${minus(res.ganadora)}, ${pct(prob[res.ganadora])}`

  // Barras de probabilidad: se crean una vez y luego solo cambia el ancho, para que se animen
  const barras = raiz.querySelector("#cv-barras")
  if (!barras.children.length) {
    barras.innerHTML = clases.map((c, i) => `<span class="cv-nombre"><i class="cv-punto cv-c${i}"></i>${esc(c)}</span>` +
      `<span class="cv-pista"><i class="cv-c${i}" style="width:0%"></i></span><span class="cv-valor"></span>`).join("")
  }
  clases.forEach((c, i) => {
    const [nombre, pista, valor] = [0, 1, 2].map((k) => barras.children[i * 3 + k])
    pista.firstElementChild.style.width = `${prob[c]}%`
    valor.textContent = pct(prob[c])
    nombre.classList.toggle("cv-gana", i === iGana)
    valor.classList.toggle("cv-gana", i === iGana)
  })
  barras.setAttribute("aria-label", "Probabilidad de cada tipo: " + clases.map((c) => `${minus(c)} ${pct(prob[c])}`).join(", "))

  const aviso = raiz.querySelector("#cv-aviso")
  aviso.hidden = res.margen >= 15
  aviso.innerHTML = `<strong>Resultado ajustado.</strong> Solo ${Math.round(res.margen)} puntos separan a «${esc(minus(res.ganadora))}» ` +
    `de «${esc(minus(res.segunda))}». Conviene leerlo como un caso dudoso entre esos dos tipos.`
  raiz.querySelector("#cv-acierto").textContent =
    `En los datos de prueba, cuando el modelo predijo «${minus(res.ganadora)}» acertó en ${res.acierto} de cada 100 casos.`

  pintarPesos(raiz, res)
  pintarCurva(raiz, data)
}

// Caso fijado frente al caso actual
function pintarComparacion(raiz, data, e) {
  const caja = raiz.querySelector("#cv-comparacion")
  const boton = raiz.querySelector("#cv-fijar")
  boton.textContent = e.fijado ? "Quitar el caso fijado" : "Fijar este caso para comparar"
  boton.setAttribute("aria-pressed", String(!!e.fijado))
  caja.hidden = !e.fijado
  if (!e.fijado) return
  const a = e.fijado.resultado.clases
  const b = data.resultado.clases
  const distintas = CAMPOS
    .map(([clave, nombre]) => [nombre, textoCampo(data, e.fijado.respuestas, clave), textoCampo(data, e.respuestas, clave)])
    .filter(([, x, y]) => x !== y)
  const filasHtml = a.map((c, i) => {
    const d = b[i].prob - c.prob
    const signo = d > 0.05 ? "+" : d < -0.05 ? "−" : "±"
    return `<tr><th scope="row"><i class="cv-punto cv-c${i}"></i>${esc(c.nombre)}</th><td>${pct(c.prob)}</td><td>${pct(b[i].prob)}</td>` +
      `<td class="${Math.abs(d) >= 5 ? "cv-fuerte" : ""}">${signo}${Math.abs(d).toFixed(1)} pts</td></tr>`
  }).join("")
  caja.innerHTML = `<table class="cv-tabla cv-tabla-comparar"><thead><tr><th scope="col">Tipo</th><th scope="col">Fijado</th>` +
    `<th scope="col">Actual</th><th scope="col">Cambio</th></tr></thead><tbody>${filasHtml}</tbody></table>` +
    (distintas.length
      ? `<p class="cv-nota"><b>Respuestas que cambiaron:</b> ` + distintas.map(([n, x, y]) => `${esc(n)}: ${esc(x)} → ${esc(y)}`).join("; ") + ".</p>"
      : `<p class="cv-nota">Cambia alguna respuesta de la ficha para ver en qué se diferencia del caso fijado.</p>`)
}

function pintarPesos(raiz, res) {
  const caja = raiz.querySelector("#cv-pesos")
  const nota = raiz.querySelector("#cv-pesos-nota")
  if (!res.pesos.length) {
    caja.innerHTML = `<p class="cv-vacio">Este caso es casi igual al caso típico de los datos, así que ninguna respuesta destaca.</p>`
    nota.textContent = ""
    return
  }
  const min = Math.min(0, ...res.pesos.map((p) => p.puntos))
  const max = Math.max(0, ...res.pesos.map((p) => p.puntos))
  const ancho = (max - min) || 1
  const cero = (-min / ancho) * 100
  caja.innerHTML = res.pesos.map((p) => {
    const w = (Math.abs(p.puntos) / ancho) * 100
    const izq = p.puntos >= 0 ? cero : cero - w
    const signo = p.puntos > 0 ? "+" : "−"
    return `<div class="cv-peso"><div class="cv-peso-texto"><b>${esc(p.factor)}</b><span>${esc(p.respuesta)}</span></div>` +
      `<div class="cv-eje" style="--cero:${cero.toFixed(1)}%"><i class="${p.puntos >= 0 ? "cv-sube" : "cv-baja"}" style="left:${izq.toFixed(1)}%;width:${w.toFixed(1)}%"></i></div>` +
      `<div class="cv-peso-valor">${signo}${Math.round(Math.abs(p.puntos))} pts</div></div>`
  }).join("")
  nota.textContent = `Puntos que cambia la probabilidad de «${minus(res.ganadora)}» gracias a cada respuesta, frente a la respuesta ` +
    "más frecuente en los datos. Un valor positivo la sube y uno negativo la baja. Es una aproximación: cada respuesta se cambia sola."
}

// ------------------------------------------------------------------ curva por edad
const G = { ancho: 520, alto: 250, izq: 46, der: 92, arr: 12, aba: 36 }
const escX = (edad) => G.izq + (edad / 90) * (G.ancho - G.izq - G.der)
const escY = (p) => G.arr + (1 - p / 100) * (G.alto - G.arr - G.aba)

function pintarCurva(raiz, data) {
  const svg = raiz.querySelector("#cv-curva")
  const curva = data.resultado.curva
  const clases = data.resultado.clases.map((c) => c.nombre)
  const edad = Math.min(data.respuestas.edad_v, 90)
  let t = ""
  for (const p of [0, 25, 50, 75, 100]) {
    t += `<line class="cv-linea-eje" x1="${G.izq}" x2="${G.ancho - G.der}" y1="${escY(p)}" y2="${escY(p)}"/>` +
      `<text x="${G.izq - 6}" y="${escY(p) + 4}" text-anchor="end">${p}${p === 100 ? " %" : ""}</text>`
  }
  for (const x of [0, 15, 30, 45, 60, 75, 90]) t += `<text x="${escX(x)}" y="${G.alto - G.aba + 16}" text-anchor="middle">${x}</text>`
  t += `<text x="${(G.izq + G.ancho - G.der) / 2}" y="${G.alto - 3}" text-anchor="middle">Edad de la víctima (años)</text>`
  t += `<line class="cv-marca-edad" x1="${escX(edad)}" x2="${escX(edad)}" y1="${G.arr}" y2="${G.alto - G.aba}"/>`
  clases.forEach((c, i) => {
    const puntos = curva.edades.map((e2, k) => `${escX(e2).toFixed(1)},${escY(curva[c][k]).toFixed(1)}`).join(" ")
    t += `<polyline class="cv-serie" points="${puntos}" style="stroke:var(--c${i})"/>`
  })
  // Nombre de cada línea al final, separados si quedan muy juntos
  const finales = clases.map((c, i) => ({ c, i, y: escY(curva[c][curva.edades.length - 1]) })).sort((a, b) => a.y - b.y)
  for (let k = 1; k < finales.length; k++) if (finales[k].y - finales[k - 1].y < 13) finales[k].y = finales[k - 1].y + 13
  for (const f of finales) t += `<text x="${G.ancho - G.der + 8}" y="${f.y + 4}" style="fill:var(--tinta);font-weight:600">${esc(f.c)}</text>`
  t += `<line class="cv-cruz" id="cv-cruz" x1="0" x2="0" y1="${G.arr}" y2="${G.alto - G.aba}" visibility="hidden"/>`
  svg.innerHTML = t
  const k = curva.edades.indexOf(edad)
  svg.setAttribute("aria-label", `Probabilidad de cada tipo de violencia según la edad de la víctima. A los ${edad} años: ` +
    clases.map((c) => `${minus(c)} ${pct(curva[c][k])}`).join(", "))
}

// Al pasar el cursor por la curva se muestran los tres valores de esa edad
function prepararCurva(raiz, e) {
  const svg = raiz.querySelector("#cv-curva")
  const globo = raiz.querySelector("#cv-globo")
  const ocultar = () => { globo.hidden = true; svg.querySelector("#cv-cruz")?.setAttribute("visibility", "hidden") }
  svg.onpointerleave = ocultar
  svg.onpointermove = (ev) => {
    const caja = svg.getBoundingClientRect()
    const x = ((ev.clientX - caja.left) / caja.width) * G.ancho
    const edad = Math.round(((x - G.izq) / (G.ancho - G.izq - G.der)) * 90)
    if (edad < 0 || edad > 90) return ocultar()
    const curva = e.data.resultado.curva
    const k = curva.edades.indexOf(edad)
    const cruz = svg.querySelector("#cv-cruz")
    cruz.setAttribute("x1", escX(edad)); cruz.setAttribute("x2", escX(edad)); cruz.setAttribute("visibility", "visible")
    globo.innerHTML = `<b>${edad} años</b>` + e.data.resultado.clases
      .map((c, i) => `<div><i style="background:var(--c${i})"></i>${esc(c.nombre)}: ${pct(curva[c.nombre][k])}</div>`).join("")
    globo.hidden = false
    const medio = globo.offsetWidth / 2
    globo.style.left = `${Math.min(Math.max((escX(edad) / G.ancho) * caja.width, medio), caja.width - medio)}px`
  }
}

// ------------------------------------------------------------------ por dentro: votos de los árboles
function pintarDentro(raiz, data, e) {
  const res = data.resultado
  const iGana = res.clases.findIndex((c) => c.nombre === res.ganadora)
  raiz.querySelector("#cv-caso-actual").innerHTML =
    `<span>Caso de «Probar un caso»:</span> <b><i class="cv-punto cv-c${iGana}"></i>Violencia ${esc(minus(res.ganadora))}, ` +
    `${pct(res.clases[iGana].prob)}</b> <a href="#cv-probar" data-ir="cv-probar">Cambiar el caso</a>`
  pintarBosque(raiz, data, e)
  if (e.arbolPedido === null) pintarCamino(raiz, data, e)
}

function pintarBosque(raiz, data, e) {
  const votos = data.resultado.votos
  const clases = data.info.clases
  const elegido = e.arbolPedido ?? data.arbol
  const lista = votos.map((v, k) => ({ n: k + 1, v, gana: indiceMayor(v) }))
  if (e.ordenVotos === "voto") lista.sort((a, b) => a.gana - b.gana || b.v[b.gana] - a.v[a.gana])
  raiz.querySelectorAll("[data-orden]").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.orden === e.ordenVotos)))
  raiz.querySelector("#cv-bosque").innerHTML = lista.map((a) =>
    `<button type="button" class="cv-c${a.gana}" data-arbol="${a.n}" aria-pressed="${a.n === elegido}" ` +
    `title="Árbol ${a.n}: ${clases.map((c, k) => `${minus(c)} ${pct0(a.v[k])}`).join(", ")}" ` +
    `aria-label="Árbol ${a.n}, vota ${esc(minus(clases[a.gana]))}"></button>`).join("")

  const cuenta = clases.map((_, k) => lista.filter((a) => a.gana === k).length)
  const orden = clases.map((c, k) => k).sort((a, b) => cuenta[b] - cuenta[a])
  const partes = orden.filter((k) => cuenta[k]).map((k) => `<b>${cuenta[k]}</b> ${cuenta[k] === 1 ? "vota" : "votan"} ${esc(minus(clases[k]))}`)
  raiz.querySelector("#cv-votos-resumen").innerHTML = (cuenta[orden[0]] === votos.length
    ? `Los ${votos.length} árboles votan ${esc(minus(clases[orden[0]]))}`
    : `De los ${votos.length} árboles, ` + (partes.length > 1 ? partes.slice(0, -1).join(", ") + " y " + partes.at(-1) : partes[0])) + "."

  const prom = data.resultado.clases.map((c) => c.prob)
  raiz.querySelector("#cv-promedio").innerHTML = `<p>El modelo no cuenta votos: promedia las probabilidades de los 150 árboles.</p>` +
    `<div class="cv-tramos cv-tramos-alto">` + prom.map((p, k) =>
      `<span class="cv-c${k}" style="flex:${p} 1 0" title="${esc(clases[k])}: ${pct(p)}">${p >= 9 ? pct0(p) : ""}</span>`).join("") + `</div>`
  const mayoria = indiceMayor(cuenta)
  const gana = indiceMayor(prom)
  raiz.querySelector("#cv-votos-nota").textContent = mayoria === gana
    ? `El promedio da ${pct(prom[gana])} a «${minus(clases[gana])}», que es exactamente el resultado de «Probar un caso».`
    : `Aquí la mayoría de árboles vota «${minus(clases[mayoria])}», pero el promedio favorece a «${minus(clases[gana])}» ` +
      `(${pct(prom[gana])}): los árboles que la eligen están más seguros.`
}

function pintarCamino(raiz, data, e) {
  const c = data.camino
  const clases = data.info.clases
  raiz.querySelector("#cv-arbol").classList.remove("cv-esperando")
  raiz.querySelector("#cv-t-arbol").textContent = `El árbol ${c.arbol} por dentro`
  const preguntas = c.pasos.length - 1
  const hoja = c.pasos[c.pasos.length - 1]
  const voto = indiceMayor(hoja.mezcla)
  raiz.querySelector("#cv-arbol-meta").textContent = `Este árbol tiene ${miles(c.hojas)} hojas y hasta ${c.profundidad} niveles. ` +
    `A este caso le hace ${preguntas} preguntas antes de votar.`
  const barra = (mezcla) => `<div class="cv-tramos" title="${clases.map((x, k) => `${x}: ${pct(mezcla[k])}`).join(" · ")}">` +
    mezcla.map((p, k) => `<span class="cv-c${k}" style="flex:${p} 1 0"></span>`).join("") + "</div>"
  const fila = (p, i) => p.pregunta
    ? `<li class="cv-paso"><span class="cv-paso-n">${i + 1}</span><span class="cv-paso-q">${esc(p.pregunta)}</span>` +
      `<span class="cv-respuesta cv-r-${p.respuesta === "Sí" ? "si" : "no"}">${esc(p.respuesta)}</span>` +
      `<div class="cv-paso-mezcla">${barra(p.mezcla)}<small>${miles(p.casos)} casos</small></div></li>`
    : `<li class="cv-paso cv-hoja"><span class="cv-paso-n">✓</span><span class="cv-paso-q"><b>Hoja: el árbol vota ` +
      `${esc(minus(clases[voto]))} con ${pct0(p.mezcla[voto])}</b></span><span></span>` +
      `<div class="cv-paso-mezcla">${barra(p.mezcla)}<small>${miles(p.casos)} casos</small></div></li>`
  let html
  if (c.pasos.length > 10 && !e.caminoAbierto) {
    const ocultas = c.pasos.length - 9
    html = c.pasos.slice(0, 5).map(fila).join("") +
      `<li class="cv-paso-mas"><button type="button" class="cv-boton cv-boton-suave" id="cv-abrir-camino">Ver las ${ocultas} preguntas intermedias</button></li>` +
      c.pasos.slice(-4).map((p, k) => fila(p, c.pasos.length - 4 + k)).join("")
  } else {
    html = c.pasos.map(fila).join("")
  }
  raiz.querySelector("#cv-camino").innerHTML = html
}

// ------------------------------------------------------------------ reto «¿Tú o el modelo?»
const POR_RONDA = 10

function prepararReto(raiz, data, e) {
  const n = data.reto.length
  e.reto = { orden: [...Array(n).keys()].sort(() => Math.random() - 0.5), pos: 0 }
  raiz.querySelector("#cv-reto-opciones").innerHTML = data.info.clases.map((c, i) =>
    `<button type="button" data-adivina="${esc(c)}"><i class="cv-punto cv-c${i}"></i>${esc(c)}</button>`).join("")
  nuevaRonda(raiz, e)
}

function nuevaRonda(raiz, e) {
  Object.assign(e.reto, { ronda: 0, tu: 0, modelo: 0, respondido: false })
  raiz.querySelector("#cv-reto-final").hidden = true
  raiz.querySelector("#cv-reto-juego").hidden = false
  mostrarCasoReto(raiz, e)
}

function casoReto(e) {
  const r = e.reto
  return e.data.reto[r.orden[r.pos % r.orden.length]]
}

function mostrarCasoReto(raiz, e) {
  const r = e.reto
  const caso = casoReto(e)
  r.respondido = false
  raiz.querySelector("#cv-ronda").textContent = `${r.ronda + 1} de ${POR_RONDA}`
  raiz.querySelector("#cv-pts-tu").textContent = r.tu
  raiz.querySelector("#cv-pts-modelo").textContent = r.modelo
  raiz.querySelector("#cv-reto-ficha").innerHTML = caso.ficha.map(([k, v]) => `<div><dt>${esc(k)}</dt><dd>${esc(v)}</dd></div>`).join("")
  raiz.querySelectorAll("[data-adivina]").forEach((b) => { b.disabled = false; b.removeAttribute("data-marca") })
  raiz.querySelector("#cv-revelado").hidden = true
  raiz.querySelector("#cv-reto-siguiente").hidden = true
  raiz.querySelector("#cv-reto-pregunta").hidden = false
}

function responderReto(raiz, e, eleccion) {
  const r = e.reto
  if (r.respondido) return
  r.respondido = true
  const caso = casoReto(e)
  const clases = e.data.info.clases
  const tuAcierta = eleccion === caso.real
  const modeloAcierta = caso.modelo === caso.real
  r.tu += tuAcierta ? 1 : 0
  r.modelo += modeloAcierta ? 1 : 0
  raiz.querySelector("#cv-pts-tu").textContent = r.tu
  raiz.querySelector("#cv-pts-modelo").textContent = r.modelo
  raiz.querySelectorAll("[data-adivina]").forEach((b) => {
    b.disabled = true
    if (b.dataset.adivina === caso.real) b.dataset.marca = "real"
    else if (b.dataset.adivina === eleccion) b.dataset.marca = "error"
  })
  const titular = tuAcierta && modeloAcierta ? "Los dos acertaron"
    : tuAcierta ? "Le ganaste al modelo en este caso"
    : modeloAcierta ? "Esta vez acertó el modelo"
    : "Los dos fallaron: es un caso difícil"
  const iReal = clases.indexOf(caso.real)
  const iModelo = clases.indexOf(caso.modelo)
  raiz.querySelector("#cv-revelado").innerHTML = `<p class="cv-titular">${esc(titular)}</p>` +
    `<dl class="cv-quien">` +
    `<div><dt>Respuesta real</dt><dd><i class="cv-punto cv-c${iReal}"></i>${esc(caso.real)}</dd></div>` +
    `<div><dt>Tú elegiste</dt><dd>${esc(eleccion)} <span class="cv-marca-r">${tuAcierta ? "✓ acierto" : "✗ fallo"}</span></dd></div>` +
    `<div><dt>El modelo dijo</dt><dd><i class="cv-punto cv-c${iModelo}"></i>${esc(caso.modelo)} (${pct0(caso.prob[iModelo])}) ` +
    `<span class="cv-marca-r">${modeloAcierta ? "✓ acierto" : "✗ fallo"}</span></dd></div></dl>` +
    `<div class="cv-tramos cv-tramos-alto" title="Probabilidades del modelo">` + caso.prob.map((p, k) =>
      `<span class="cv-c${k}" style="flex:${p} 1 0" title="${esc(clases[k])}: ${pct(p)}">${p >= 12 ? pct0(p) : ""}</span>`).join("") + `</div>`
  raiz.querySelector("#cv-revelado").hidden = false
  raiz.querySelector("#cv-reto-pregunta").hidden = true
  const sig = raiz.querySelector("#cv-reto-siguiente")
  sig.textContent = r.ronda + 1 >= POR_RONDA ? "Ver el resultado" : "Siguiente caso"
  sig.hidden = false
  sig.focus({ preventScroll: true })
}

function siguienteReto(raiz, e) {
  const r = e.reto
  r.pos += 1
  r.ronda += 1
  if (r.ronda < POR_RONDA) { mostrarCasoReto(raiz, e); return }
  // Fin de la ronda
  const casos = e.data.reto
  const aciertoMuestra = casos.filter((c) => c.modelo === c.real).length / casos.length * 100
  const titular = r.tu > r.modelo ? "¡Le ganaste al modelo!" : r.tu === r.modelo ? "Empate" : "Ganó el modelo"
  raiz.querySelector("#cv-reto-juego").hidden = true
  const final = raiz.querySelector("#cv-reto-final")
  final.innerHTML = `<p class="cv-titular">${titular}</p>` +
    `<p>Acertaste <b>${r.tu} de ${POR_RONDA}</b> y el modelo <b>${r.modelo} de ${POR_RONDA}</b>.</p>` +
    `<p>En los ${casos.length} casos de este reto el modelo acierta ${pct0(aciertoMuestra)}, y en los ` +
    `${miles(e.data.info.n_prueba)} casos de prueba, ${pct(e.data.info.prueba.accuracy * 100)}. Con diez casos la suerte ` +
    `pesa mucho: por eso los modelos se evalúan con miles.</p>` +
    `<button type="button" class="cv-boton cv-boton-claro" id="cv-reto-otra">Jugar otra ronda</button>`
  final.hidden = false
}
