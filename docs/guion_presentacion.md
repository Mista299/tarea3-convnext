# Guion de presentación — ConvNeXt (Tarea 3)

**Evento:** Tarea 3 · Procesamiento digital de imágenes
**Modelo elegido:** ConvNeXt (Liu et al., CVPR 2022) — "CNN tipo Transformer"
**Duración máxima:** 10 minutos
**Formato:** 3 personas · 3 bloques · 15 diapositivas

---

## 0. Reglas de la puesta en escena

| Regla | Detalle |
|---|---|
| Reloj visible | Cada persona lleva un cronómetro o la diapositiva 2 marca el bloque. |
| Silencio entre bloques | Quien termina dice "Continúo con…". Máximo 2 s de silencio. |
| Frases ancla | Cada persona tiene 3 frases ancla (en negrilla en el guion). Son el "esqueleto" si se traban. |
| No leer | Las diapositivas ya tienen los datos: el guion es para lo que NO está escrito. |
| Respaldo | Si algo falla: PDF de la presentación en la misma carpeta (`slides/output/`). |
| Demo en vivo | `python src/serve.py --port 8000` levanta la demo web (predicción en vivo + estadísticas) para acompañar la diapositiva 14. |
| Señuelo de tiempo | Si van atrasado, se salta la diapositiva 14 (Grad-CAM) y se cierra en la 15. |

**Tabla de tiempos (objetivo)**

| Diapositiva | Contenido | Persona | Tiempo | Acumulado |
|---|---|---|---|---|
| 1 | Portada | P1 | 0:15 | 0:15 |
| 2 | Agenda | P1 | 0:15 | 0:30 |
| 3 | Divisor bloque 01 | P1 | 0:05 | 0:35 |
| 4 | Los 4 cambios de diseño | P1 | 0:55 | 1:30 |
| 5 | La familia de modelos | P1 | 1:05 | 2:35 |
| 6 | Divisor bloque 02 | P2 | 0:05 | 2:40 |
| 7 | Arquitectura general | P2 | 0:50 | 3:30 |
| 8 | El bloque ConvNeXt | P2 | 0:55 | 4:25 |
| 9 | Tabla capa por capa | P2 | 1:30 | 5:55 |
| 10 | Divisor bloque 03 | P3 | 0:05 | 6:00 |
| 11 | Implementación y receta | P3 | 0:45 | 6:45 |
| 12 | Curvas de entrenamiento | P3 | 0:35 | 7:20 |
| 13 | Matriz de confusión y métricas | P3 | 0:45 | 8:05 |
| 14 | Prueba funcional (Grad-CAM) | P3 | 0:40 | 8:45 |
| 15 | Comparación, conclusiones | P3 | 0:55 | 9:40 |
| — | "Gracias" / preguntas | P3 | 0:20 | 10:00 |

---

# BLOQUE 1 — CONTEXTO (Persona 1) · 2 min 35 s

### Diapositiva 1 · Portada — 0:15

> "Buenos días. Somos el **Equipo 03** y presentamos **ConvNeXt**: una red convolucional
> que fue rediseñada por completo con las piezas que hicieron posible al Transformer.
> En estos diez minutos vamos a ver tres cosas: **qué es**, **cómo está hecha capa por capa**
> y **qué da cuando la entrenamos de verdad**."

*(Señalar la franja de la arquitectura al pie. No leer los tres puntos de la franja.)*

**Frase ancla 1:** "ConvNeXt es una CNN que aprendió de los Transformers."

### Diapositiva 2 · Agenda — 0:15

> "La exposición va en tres bloques. Yo abro con el **contexto**: por qué una CNN
> 'tipo Transformer'. Mi compañero sigue con la **anatomía del modelo**, capa por capa.
> Y la última persona cierra con la **implementación y los resultados**: el código,
> el entrenamiento y la prueba funcional."

*(Avanzar con el clic. Es la diapositiva que sirve de cronómetro: aquí arranca el bloque 2.)*

### Diapositiva 3 · Divisor 01 — 0:05

> "Empiezo por el contexto."

### Diapositiva 4 · Los cuatro cambios de diseño — 0:55

> "El punto de partida es este: la autoatención se llevó la visión por computer, pero
> tiene un costo alto, porque el número de interacciones crece con el cuadrado del
> número de parches. Y en paralelo, las convoluciones se habían quedado atrás en
> detalles de diseño: seguían usando BatchNorm, ReLU y convoluciones densas.
>
> **ConvNeXt no inventa una arquitectura: reescribe el bloque convolucional clásico
> con cuatro piezas que ya estaban validadas en el Transformer.**
>
> Primera: **LayerNorm** en lugar de BatchNorm, que normaliza por canal y no por lote.
> Segunda: **GELU** en lugar de ReLU, que da transiciones más suaves.
> Tercera: **convolución depthwise de 7×7**, que da un campo receptivo muy amplio
> usando un solo filtro por canal.
> Y cuarta: en lugar de mezclar canales con una convolución densa, se usa una **MLP**
> que expande cuatro veces y vuelve a proyectar: exactamente la MLP del Transformer.
>
> El resultado, según el paper: con el mismo presupuesto que Swin-T, ConvNeXt-Tiny
> sube de 81,3 % a 82,1 % en ImageNet."

*(No leer los cuatro bullets de la derecha: ya están escritos. Señalar el diagrama superior.)*

**Frase ancla 2:** "Son cuatro cambios de diseño, no un invento nuevo."

### Diapositiva 5 · La familia de modelos — 1:05

> "Para ubicarlo, este es el mapa. ResNet, en 2015, populariza el bloque residual.
> EfficientNet, en 2019, escala de forma compuesta para llegar a los móviles.
> El ViT, en 2020, trae el Transformer a la visión, y Swin, en 2021, usa ventanas
> jerárquicas para detectar y segmentar objetos.
>
> **ConvNeXt aparece en 2022 y se ubica en la categoría de Transformers de visión,
> pero su bloque es una convolución.** Por eso la tarea lo llama 'CNN tipo Transformer'.
>
> Y la comparación de la derecha es la importante: no estamos comparando modelos
> con presupuestos distintos. ResNet-50, Swin-T y ConvNeXt-Tiny se entrenaron
> **con la misma receta** en el paper: 25,6, 28,3 y 28,6 millones de parámetros
> respectivamente. Aun así, ConvNeXt gana: 80,4 %, 81,3 % y 82,1 %.
>
> Es decir: **con el mismo costo computacional, la convolución bien rediseñada
> le gana al Transformer.**"

*(Señalar la fila resaltada de ConvNeXt en la tabla y las tres barras.)*

---

# BLOQUE 2 — ANATOMÍA (Persona 2) · 3 min 20 s

> "Gracias. Continúo con la anatomía del modelo, capa por capa."

### Diapositiva 6 · Divisor 02 — 0:05

> "Segundo bloque: anatomía."

### Diapositiva 7 · Arquitectura general — 0:50

> "Este es el recorrido completo del tensor, de izquierda a derecha.
>
> **Entrada:** una imagen de 32 por 32 con tres canales.
> **Stem:** una convolución de 4 por 4 con paso 4, que es lo que se llama *patchify*:
> la imagen se convierte en una cuadrícula de 64 parches de 4 por 4. Cada parche
> se convierte en un vector de 64 canales. Es literalmente el mismo concepto de
> *patch* del Transformer, y a partir de aquí la red trabaja con tensores, no con imágenes.
>
> Después vienen **cuatro etapas**. En cada una se repite el mismo bloque, y entre
> etapas hay un *downsample*: la resolución se divide entre dos y los canales se duplican.
> Pasamos de 8×8 con 64 canales, a 4×4 con 128, a 2×2 con 256, y a 1×1 con 512.
>
> La profundidad no es uniforme: tres bloques, tres bloques, **nueve bloques** en la tercera
> etapa, y tres en la última. La etapa profunda es la que más parámetros tiene.
>
> Y se cierra con la **cabeza**: normalización, pooling global y una capa lineal
> que entrega las diez clases de CIFAR-10."

*(Recorrer con el puntero, de izquierda a derecha, sin leer los textos de las cajas.)*

### Diapositiva 8 · El bloque ConvNeXt — 0:55

> "Este bloque se repite 18 veces, así que vale la pena mirarlo por dentro.
>
> **Primero, la mezcla espacial:** una convolución depthwise de 7×7. *Depthwise* significa
> que cada canal se procesa por separado, con su propio filtro. Por eso una
> convolución densa de 7×7 normal costaría 49 veces más: 49 filtros por canal en vez de uno.
>
> **Segundo, la normalización:** un LayerNorm.
>
> **Tercero, la mezcla de canales:** una MLP. Linear que expande de C a 4C, GELU,
> y otro Linear que vuelve de 4C a C. Esta es la misma MLP del bloque del Transformer.
>
> **Cuarto, el LayerScale:** multiplicamos la rama residual por un vector entrenable
> llamado gamma, que se inicializa en uno por un millón. ¿Para qué? Para que al principio
> el bloque sea casi la identidad y el residuo crezca de forma gradual y estable.
>
> **Y quinto, la suma residual**, que es lo que permite apilar 18 bloques sin que
> la señal se degrade.
>
> Encima de todo eso va el *DropPath*: durante el entrenamiento se descartan bloques
> al azar con probabilidad creciente, de cero a 0,1. Es regularización."

*(Si hay tiempo, señalar la flecha naranja que vuelve por debajo: la conexión residual.)*

**Frase ancla 3:** "Mezcla espacial con 7×7 profunda, mezcla de canales con la MLP, y un residuo controlado por gamma."

### Diapositiva 9 · Tabla capa por capa — 1:30

> "Esta es la tabla que pedía el enunciado: cada capa, su forma de entrada y salida,
> cuántos parámetros tiene y para qué sirve. La lectura es por bloques.
>
> **La 1 y la 2 son el stem:** la convolución de patchify, que de 3×32×32 pasa a
> 64×8×8 con 3 136 parámetros, y el LayerNorm inicial.
>
> **La 3, la depthwise 7×7**, mezcla espacial dentro de la etapa y cuesta 3 200 parámetros.
> **La 4**, el LayerNorm que estabiliza la entrada de la MLP.
> **La 5**, la MLP: expande de 64 a 256 canales, aplica GELU y vuelve a proyectar;
> 16 576 parámetros y, ojo, **la forma del tensor no cambia**: seguimos en 64×8×8.
> Esto es importante: la MLP mezcla canales, no posiciones.
>
> **La 6**, el LayerScale: solo 64 números, uno por canal.
> **La 7**, la suma residual, que no añade parámetros pero es la que sostiene la profundidad.
>
> **La 8**, el downsample entre etapas: normalización y una convolución de 2×2 con paso 2;
> es el punto donde la resolución cae de 8×8 a 4×4 y los canales suben de 64 a 128.
>
> **La 9** recuerda que la etapa 3, la de nueve bloques, es la más pesada:
> casi 5 millones de parámetros. **Y la 10** es la cabeza: normalización, pooling global
> y la lineal de 512 a 10.
>
> En total, **12 210 122 parámetros**. Y para tener la referencia oficial: la versión
> de ImageNet, ConvNeXt-Tiny, tiene 28,6 millones y 4,5 GFLOPs por imagen."

*(Si va bien de tiempo: señalar que el MLP no cambia la forma del tensor. Si va mal: ir directo a la fila 9 y al total.)*

---

# BLOQUE 3 — IMPLEMENTACIÓN Y RESULTADOS (Persona 3) · 3 min 40 s

> "Gracias. Cierro con la parte experimental: implementación, entrenamiento y resultados."

### Diapositiva 10 · Divisor 03 — 0:05

> "Tercer bloque: implementación y resultados."

### Diapositiva 11 · Implementación y receta — 0:45

> "Todo está hecho desde cero en PyTorch, sin usar `torchvision.models`.
>
> El **conjunto de datos es CIFAR-10**, no MNIST, que está vetado en la enunciación.
> Lo bajamos de un espejo, lo convertimos al formato oficial y lo partimos en
> 5 000 de validación y 10 000 de prueba; de los 45 000 de entrenamiento usamos un
> subconjunto de 20 000 porque el equipo es una CPU compartida.
> Guardamos la validación aparte para elegir el mejor checkpoint, sin tocar el test.
>
> La **receta de optimización** es la del paper: AdamW con tasa 4e-3 y decaimiento 0,05,
> sin aplicar decaimiento a los sesgos ni al gamma; calendario coseno con una época de
> calentamiento; *label smoothing* 0,1; *drop path* 0,1; y el LayerScale inicializado
> en uno por un millón.
>
> Lo ajustamos al equipo: entrenamos **doce épocas sobre CPU** (8 más 4 de afinamiento), sobre
> **20 000 imágenes**, en **2 horas y media** de CPU compartida; así que desactivamos
> la mezcla Mixup/CutMix y usamos una aumentación más ligera, porque con un calendario
> corto la regularización fuerte retrasa la convergencia. Eso está documentado en el código."

*(Señalar el pipeline de arriba y las dos cajas de abajo.)*

### Diapositiva 12 · Curvas de entrenamiento — 0:35

> "Estas son las curvas. La **pérdida baja de forma sostenida** en entrenamiento y en
> validación, y lo más importante: **las dos trayectorias van en paralelo**, así que
> en estas doce épocas no hay sobreajuste; el modelo todavía está aprendiendo
> y no se ha memorizado el conjunto de entrenamiento.
>
> El comportamiento del final de la curva, donde la pérdida se aplana, es el decaimiento
> coseno de la tasa de aprendizaje: cuando el paso se hace pequeño, el modelo se estabiliza.
>
> Abajo están los números de esta corrida: **54,5 % de exactitud sobre el conjunto de
> prueba**, un macro-F1 de **54,1 %**, la época 11 de 12 como la mejor, y **2 horas 29
> minutos** de entrenamiento en CPU compartida (78 minutos las primeras 8 épocas y 70
> minutos las 4 de afinamiento). El modelo todavía está aprendiendo: con más épocas sube, y esa
> es justamente la limitación que comento al final."

*(Señalar el panel azul de abajo con los cuatro indicadores.)*

### Diapositiva 13 · Matriz de confusión y métricas por clase — 0:45

> "Esta es la prueba funcional sobre las 10 000 imágenes de prueba.
>
> A la izquierda, la **matriz de confusión normalizada**: cada fila es una clase real
> y cada columna la clase predicha. La diagonal son los aciertos.
>
> Se ve clarísimo que **la diagonal domina**, y que los errores se concentran en
> **pares semánticamente cercanos**: el tractor con el automóvil, y el gato con la rana.
> Eso es exactamente lo que esperábamos: son las clases que comparten forma y textura.
>
> A la derecha, **precisión, exhaustividad y F1 por clase**. El macro-F1, que promedia
> las diez clases por igual, está en línea con la exactitud global, es decir que
> **no estamos haciendo trampa con una sola clase fácil**."

*(No leer las 10 barras: señalar los dos o tres puntos correspondientes a la derecha.)*

### Diapositiva 14 · Prueba funcional con Grad-CAM — 0:40

> *Si hay proyector con navegador: se abre la demo (`python src/serve.py`) en otra
> ventana y se arrastra una imagen cualquiera; la predicción y el mapa de saliencia
> salen en ~100 ms.*

> "Además de las métricas, queríamos verificar que la red mira el objeto y no el fondo.
> Para eso usamos **Grad-CAM**: se toma el gradiente de la clase predicha respecto a la
> activación de la última etapa, y se promedia para obtener un mapa de saliencia.
>
> En la fila de arriba están las imágenes originales y abajo el mapa superpuesto:
> **la luz se concentra justo sobre el animal o el vehículo**, incluso en las imágenes
> donde el objeto está pequeño o de lado.
>
> Abajo se ven aciertos y errores con su clase predicha. Y la conclusión es simple:
> **la red aprendió la tarea, no un atajo del fondo.**"

### Diapositiva 15 · Comparación, conclusiones y cierre — 0:55

> "Para cerrar, comparamos contra un **control**: la misma macro-arquitectura, los mismos
> bloques por etapa, las mismas imágenes y el mismo número de épocas, pero con el bloque
> convolucional clásico —convolución 3×3 densa, BatchNorm y ReLU—.
>
> El resultado está en las tres barras. Comparamos en la **época 8**, donde los dos
> modelos han visto exactamente los mismos datos, la misma tasa de aprendizaje y el
> mismo final de calendario: ConvNeXt alcanza el **53,5 %** de exactitud de validación
> y el control se queda en el **35,2 %**. En el conjunto de prueba: 54,5 % frente a 34,5 %.
>
> Y además ConvNeXt lo consigue con **la mitad de parámetros y menos de la mitad del
> costo computacional**: el control necesita 24,4 millones de parámetros frente a
> 12,2 millones, y 0,082 frente a 0,035 GMACs por imagen.
>
> Fíjense además en las curvas: el control **sobreajusta antes** —su validación se hunde
> entre las épocas 3 y 6 mientras el entrenamiento sigue bajando— y después tarda más
> en recuperarse. Tiene el doble de parámetros y no tiene ni LayerScale ni DropPath.
>
> Es decir: el diseño del bloque importa más que el tamaño de la red.
>
> Y las conclusiones del trabajo son tres: primero, **ConvNeXt es más eficiente que
> una CNN clásica en el mismo presupuesto**; segundo, **la evidencia está en el detalle
> del diseño**: normalización, activación, depthwise, MLP y LayerScale; y tercero,
> **la red funciona de verdad**: es un entrenamiento completo, con validación, checkpoint
> y prueba funcional sobre las 10 000 imágenes de prueba, con 54,5 % de exactitud.
>
> Como limitación, los números absolutos quedan lejos de los del paper porque entrenamos
> doce épocas en CPU sobre imágenes de 32×32; con el calendario completo de 300 épocas
> y el dataset completo, la brecha se cierra.
>
> Gracias por su atención. Quedamos atentos a las preguntas."

*(Señalar las referencias de la derecha. No leerlas.)*

**Frase ancla 4:** "Mismo presupuesto: el bloque bien diseñado gana en exactitud y en costo."

---

## Plan B — si se acaba el tiempo

1. **Saltar la diapositiva 14** (Grad-CAM) y decir: *"la verificación visual con Grad-CAM
   la dejamos en el material escrito"*.
2. **En la 13**, mostrar solo la matriz de confusión y mencionar el macro-F1.
3. **En la 9**, ir directamente a la fila de la etapa 3 y al total de parámetros.
4. **Nunca saltarse la 15**: es la diapositiva que cierra el trabajo y la que se recuerda.

## Preguntas probables (respuesta de 20 segundos)

| Pregunta | Respuesta corta |
|---|---|
| ¿Por qué no usaron MNIST? | Está vetado en la enunciación; usamos CIFAR-10, con el mismo formato y protocolo. |
| ¿Por qué 12 épocas si el paper usa 300? | El entrenamiento es sobre CPU en un equipo compartido: 12 épocas ya muestran la tendencia completa y el costo fue de minutos. El resto del calendario está en el código, listo para ejecutarse. |
| ¿Cambiar BatchNorm por LayerNorm no rompe la escala de las activaciones? | No: LayerNorm normaliza por canal y Learnable gamma/Beta lo reescala; además el LayerScale inicializado en 1e-6 hace que la rama residual arranque casi como identidad. |
| ¿Qué pasa si se quita el MLP? | El bloque se vuelve una convolución profunda común; es la pieza que más aporta junto con el depthwise, y por eso la comparamos con un control de bloque clásico. |
| ¿Por qué no usaron ViT o Swin, que son más "modernos"? | El enunciado deja elegir un modelo de la tabla; elegimos ConvNeXt porque es exactamente el caso "CNN tipo Transformer" y porque su implementación es AutoML, con receta reproducible. |
| ¿Los resultados son comparables con los del paper? | No directamente: el paper entrena en ImageNet con 224×224 y 300 épocas; aquí usamos CIFAR-10 con 32×32 y 12 épocas. La comparación interna (control vs. ConvNeXt) sí es justa porque comparten protocolo. |

---

## Checklist antes de exponer

- [ ] PPTX abierto en modo presentador (`slides/output/ConvNeXt_Tarea3.pptx`) y PDF de respaldo.
- [ ] Los tres con el guion impreso o en el teléfono (una columna: "diapositiva → qué digo").
- [ ] Cronómetro visible para la Persona 3, que es la que cierra.
- [ ] Probar el proyector: las figuras son PNG de 200 dpi, se ven bien a 16:9.
- [ ] Verificar que la numeración de diapositivas coincide con esta tabla (1 a 15).
- [ ] Ensayo completo con cronómetro: objetivo 9:30–9:45, nunca más de 10:00.
