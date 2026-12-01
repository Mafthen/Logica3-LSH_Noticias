"""Genera un corpus ficticio reproducible para NewsMatch LSH.
Ejecutar desde el repositorio: python scripts/generate_dataset.py
No necesita librerías externas ni acceso a internet.
"""
import csv
from itertools import combinations
from pathlib import Path

# Cada tupla contiene título, tres oraciones base y una oración alternativa.
EVENTS = [
    ("Universidad anuncia becas de ingeniería",
     "La universidad anunció nuevas becas para estudiantes de ingeniería durante el próximo semestre.",
     "Las inscripciones comenzarán el lunes y estarán abiertas durante tres semanas.",
     "El programa beneficiará a doscientos estudiantes con dificultades económicas y buen rendimiento académico.",
     "Los aspirantes deberán presentar su historial académico mediante el portal de bienestar universitario."),
    ("Biblioteca municipal amplía su horario",
     "La biblioteca municipal ampliará su horario de atención durante la temporada de exámenes escolares.",
     "Las salas de lectura permanecerán abiertas hasta las nueve de la noche de lunes a viernes.",
     "Los usuarios podrán reservar espacios de estudio y consultar materiales digitales sin costo adicional.",
     "La administración incorporará personal de apoyo para atender el aumento previsto de visitantes."),
    ("Nuevos buses eléctricos para el corredor norte",
     "La empresa de transporte presentó veinte buses eléctricos destinados al corredor norte de la ciudad.",
     "Los vehículos cuentan con rampas de acceso y sistemas de información para los pasajeros.",
     "La operación comenzará después de las pruebas técnicas en las estaciones de recarga del terminal.",
     "La renovación de la flota busca reducir el ruido y las emisiones del transporte urbano."),
    ("Restauración de un humedal urbano",
     "Un equipo de biólogos inició la restauración de un humedal afectado por residuos y plantas invasoras.",
     "Los voluntarios retirarán materiales contaminantes y sembrarán especies nativas cerca de las orillas.",
     "El seguimiento de las aves y la calidad del agua permitirá evaluar los resultados del proyecto.",
     "La comunidad podrá participar en jornadas de observación ambiental durante los fines de semana."),
    ("Torneo escolar de ajedrez",
     "El colegio central organizará un torneo de ajedrez para estudiantes de secundaria de toda la región.",
     "La competencia se realizará mediante rondas de quince minutos y tendrá tres categorías de edad.",
     "Los participantes recibirán material de entrenamiento y los finalistas representarán al municipio en otra competencia.",
     "Los docentes de matemáticas acompañarán las partidas y resolverán dudas sobre el reglamento."),
    ("Museo abre exposición de fotografía",
     "El museo de arte contemporáneo inaugurará una exposición de fotografías sobre la transformación del paisaje rural.",
     "La muestra reúne imágenes tomadas por artistas locales durante los últimos cinco años.",
     "Las visitas guiadas explicarán las técnicas de iluminación y la historia detrás de cada colección.",
     "El catálogo digital incluirá entrevistas con los fotógrafos y comentarios del equipo curatorial."),
    ("Investigadores prueban sensores agrícolas",
     "Un laboratorio agrícola desarrolló sensores económicos para medir la humedad del suelo en cultivos pequeños.",
     "Los dispositivos envían lecturas periódicas a una aplicación que recomienda cuándo iniciar el riego.",
     "Las pruebas de campo compararán el consumo de agua con el de los sistemas tradicionales.",
     "Los técnicos ofrecerán talleres para que los agricultores puedan instalar y mantener los equipos."),
    ("Hospital incorpora unidad de rehabilitación",
     "El hospital regional inauguró una unidad de rehabilitación física para pacientes que requieren terapias ambulatorias.",
     "El servicio dispone de equipos de movilidad y profesionales especializados en recuperación muscular.",
     "Las citas se programarán por remisión médica y el personal realizará evaluaciones individuales de progreso.",
     "La nueva sala permitirá atender a más pacientes sin trasladarlos a instituciones de otras ciudades."),
    ("Festival de música independiente",
     "El parque cultural recibirá un festival de música independiente con agrupaciones de distintos géneros musicales.",
     "Los conciertos se distribuirán en dos escenarios y las actividades comenzarán al caer la tarde.",
     "La organización habilitará espacios para talleres de producción sonora y venta de discos artesanales.",
     "Los asistentes podrán consultar la programación de artistas mediante un mapa interactivo del recinto."),
    ("Planta piloto de reciclaje de vidrio",
     "Una cooperativa puso en marcha una planta piloto para recuperar envases de vidrio provenientes de comercios.",
     "El proceso incluye separación por colores lavado y trituración antes del transporte hacia las fábricas.",
     "Los operarios registrarán el volumen recuperado para calcular cuánto material deja de llegar al relleno sanitario.",
     "Los negocios participantes recibirán recipientes especiales para almacenar las botellas de manera segura."),
    ("Observatorio registra lluvia de meteoros",
     "El observatorio astronómico preparó una jornada nocturna para registrar una lluvia de meteoros visible desde la montaña.",
     "Los investigadores utilizarán cámaras de larga exposición y telescopios orientados hacia zonas despejadas del cielo.",
     "Las imágenes obtenidas se analizarán para estimar la frecuencia y dirección de los objetos luminosos.",
     "Los aficionados podrán asistir con linternas de luz roja para evitar interferencias con las observaciones."),
    ("Mercado campesino incorpora productores",
     "El mercado campesino incorporará nuevos puestos de productores de frutas verduras y alimentos artesanales.",
     "Los comerciantes tendrán espacios señalizados para exhibir mercancías y mantener condiciones adecuadas de conservación.",
     "La iniciativa busca facilitar la venta directa y fortalecer los ingresos de las familias rurales.",
     "Las asociaciones agrícolas organizarán degustaciones para presentar productos de temporada a los compradores."),
    ("Ciclovía conecta dos barrios",
     "La alcaldía habilitó un tramo de ciclovía que conecta dos barrios con la zona comercial.",
     "El recorrido incluye señalización horizontal cruces protegidos y lugares para estacionar bicicletas.",
     "Los técnicos revisarán el flujo de ciclistas durante el primer mes para identificar ajustes necesarios.",
     "La apertura estará acompañada por actividades educativas sobre convivencia entre peatones y ciclistas."),
    ("Centro tecnológico abre curso de robótica",
     "El centro tecnológico abrió un curso gratuito de robótica para jóvenes interesados en programación y electrónica.",
     "Los participantes construirán pequeños robots con motores sensores y placas de control reutilizables.",
     "La formación concluirá con una demostración pública de los prototipos desarrollados durante las sesiones.",
     "Los instructores publicarán guías prácticas para que los alumnos puedan repetir los ejercicios en casa."),
    ("Reserva forestal instala cámaras de fauna",
     "Una reserva forestal instaló cámaras automáticas para estudiar los animales que transitan por sus senderos.",
     "Los equipos se activan con movimiento y almacenan fotografías incluso durante las horas nocturnas.",
     "El registro ayudará a identificar especies y evaluar la conectividad entre diferentes sectores del bosque.",
     "Los guardabosques revisarán las baterías y las tarjetas de memoria en recorridos programados."),
    ("Teatro presenta nueva obra comunitaria",
     "El teatro comunitario estrenará una obra escrita a partir de relatos compartidos por habitantes del barrio.",
     "El elenco está formado por actores aficionados que han participado en ensayos durante cuatro meses.",
     "Después de cada función habrá un diálogo con el público sobre los personajes y sus historias.",
     "El vestuario y la escenografía fueron elaborados en talleres abiertos con materiales reutilizados."),
    ("Sistema de alerta para crecientes de río",
     "El instituto de gestión del riesgo instaló estaciones para monitorear el nivel de un río cercano.",
     "Los sensores enviarán mediciones a una central que detectará aumentos rápidos del caudal durante las lluvias.",
     "Los habitantes recibirán avisos preventivos y participarán en ejercicios de evacuación previamente coordinados.",
     "El equipo técnico contrastará los datos con registros de precipitación de las estaciones meteorológicas."),
    ("Escuela rural recibe conexión a internet",
     "Una escuela rural recibió equipos de conectividad para ampliar el acceso a recursos educativos en línea.",
     "La instalación incluye antenas y puntos de acceso distribuidos entre las aulas y la biblioteca.",
     "Los maestros utilizarán el servicio para consultar materiales de clase y participar en capacitaciones virtuales.",
     "La comunidad educativa contará con una guía para el uso responsable de los dispositivos compartidos."),
    ("Equipo local inaugura pista de atletismo",
     "El club de atletismo inauguró una pista renovada para entrenamientos de velocidad y pruebas de resistencia.",
     "La superficie cuenta con carriles señalizados y zonas destinadas al calentamiento de los deportistas.",
     "Los entrenadores establecerán horarios separados para las categorías infantiles juveniles y mayores.",
     "Las competencias de apertura servirán para comprobar las condiciones del nuevo espacio deportivo."),
    ("Jardín botánico conserva semillas nativas",
     "El jardín botánico inició una colección de semillas nativas para conservar la diversidad vegetal de la región.",
     "Las muestras serán clasificadas y almacenadas bajo condiciones controladas de temperatura y humedad.",
     "Los especialistas realizarán pruebas de germinación para comprobar la viabilidad de las semillas conservadas.",
     "La colección incluirá registros sobre el lugar de origen y las características de cada especie."),
    ("Aeropuerto habilita nueva sala de espera",
     "El aeropuerto regional habilitó una sala de espera adicional para atender el crecimiento de pasajeros.",
     "La infraestructura incluye asientos accesibles pantallas informativas y conexiones para cargar dispositivos electrónicos.",
     "El personal de operaciones supervisará la circulación de viajeros durante los horarios de mayor demanda.",
     "La administración ajustará la distribución de puertas según los resultados del periodo inicial de funcionamiento."),
    ("Archivo histórico digitaliza mapas antiguos",
     "El archivo histórico comenzó la digitalización de mapas antiguos que documentan el crecimiento de la ciudad.",
     "Los restauradores revisarán el estado del papel antes de capturar imágenes de alta resolución.",
     "Los investigadores podrán consultar las copias digitales junto con fichas sobre la fecha y procedencia.",
     "El proyecto reducirá la manipulación de originales frágiles y facilitará su estudio a distancia."),
    ("Laboratorio ensaya paneles solares flexibles",
     "Un grupo de investigadores inició ensayos de paneles solares flexibles para aplicaciones en superficies curvas.",
     "Las mediciones consideran la producción eléctrica bajo diferentes niveles de iluminación y temperatura ambiente.",
     "El equipo comparará la resistencia de los materiales después de varios ciclos de flexión mecánica.",
     "Los resultados permitirán seleccionar los prototipos más adecuados para una siguiente fase de pruebas."),
    ("Feria de emprendimiento estudiantil",
     "La facultad organizará una feria de emprendimiento para mostrar iniciativas creadas por estudiantes de distintas carreras.",
     "Los equipos presentarán sus prototipos y explicarán los problemas que buscan resolver con cada propuesta.",
     "Un panel de invitados ofrecerá comentarios sobre viabilidad comercial diseño y sostenibilidad de los proyectos.",
     "La programación incluye sesiones breves de orientación para quienes deseen continuar desarrollando sus ideas."),
    ("Refugio organiza jornada de adopción animal",
     "El refugio municipal realizará una jornada de adopción para encontrar hogares responsables a perros y gatos.",
     "El personal veterinario revisará el estado de salud de los animales antes de presentar cada caso.",
     "Las familias interesadas recibirán información sobre alimentación cuidados y adaptación durante las primeras semanas.",
     "Los voluntarios coordinarán entrevistas y visitas de seguimiento para acompañar el proceso de adopción."),
    ("Empresa prueba empaques compostables",
     "Una empresa de alimentos comenzó a probar empaques compostables fabricados con residuos de origen vegetal.",
     "Las pruebas evaluarán la resistencia del material frente a la humedad y los cambios de temperatura.",
     "El equipo de calidad verificará si los envases mantienen las condiciones de conservación de los productos.",
     "Los resultados se utilizarán para decidir qué presentaciones podrían reemplazar los empaques convencionales."),
    ("Acueducto renueva tuberías antiguas",
     "La empresa de acueducto inició la sustitución de tuberías antiguas en varios sectores residenciales.",
     "Las cuadrillas trabajarán por tramos para limitar las interrupciones del suministro de agua potable.",
     "Los ingenieros realizarán pruebas de presión y verificarán las conexiones antes de habilitar el servicio.",
     "Los residentes recibirán avisos con los horarios previstos de intervención de cada cuadra."),
    ("Escuela de cocina ofrece talleres",
     "La escuela de cocina abrió talleres de preparación de alimentos con ingredientes tradicionales de la región.",
     "Los alumnos aprenderán técnicas de conservación y métodos de cocción utilizados por cocineros locales.",
     "Cada sesión terminará con una degustación y una explicación sobre el origen de los ingredientes.",
     "Los organizadores compartirán recetarios sencillos para reproducir las preparaciones con utensilios domésticos."),
    ("Centro de datos ensaya refrigeración eficiente",
     "Un centro de datos comenzó a evaluar un sistema de refrigeración que ajusta su funcionamiento según la carga informática.",
     "Los sensores registrarán temperaturas y consumo energético en distintos puntos de los gabinetes de servidores.",
     "El equipo comparará las mediciones con registros históricos para estimar posibles ahorros de electricidad.",
     "La instalación continuará operando con mecanismos de respaldo mientras se realizan las pruebas técnicas."),
    ("Club de lectura realiza intercambio de libros",
     "El club de lectura del centro cultural organizó un intercambio de libros entre habitantes de diferentes edades.",
     "Los participantes podrán llevar novelas ensayos y cuentos en buen estado para compartir con otros lectores.",
     "La actividad incluirá conversaciones sobre autores favoritos y recomendaciones para los próximos encuentros.",
     "Los ejemplares que no encuentren nuevos lectores serán donados a pequeñas bibliotecas comunitarias."),
]


def write_csv(path, rows, fields):
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def build_dataset():
    news = []
    pairs = []
    for group_number, (title, s1, s2, s3, extra) in enumerate(EVENTS, start=1):
        group_id = f"G{group_number:03d}"
        versions = [
            ("original", " ".join([s1, s2, s3])),
            ("ampliada", " ".join([s1, s2, s3, extra])),
            ("modificada", " ".join([s1, extra, s3])),
            ("reordenada", " ".join([s2, s1, s3])),
            ("resumida", " ".join([s1, s3])),
        ]
        ids = []
        for version, text in versions:
            news_id = f"N{len(news) + 1:03d}"
            ids.append(news_id)
            news.append({"id": news_id, "title": title, "text": text,
                         "group_id": group_id, "version": version})
        for left, right in combinations(ids, 2):
            pairs.append({"id_a": left, "id_b": right, "group_id": group_id})
    return news, pairs


def main():
    data_dir = Path(__file__).resolve().parents[1] / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    news, pairs = build_dataset()
    # Dos parejas del mismo grupo y dos noticias de otros grupos.
    demo_ids = {"N001", "N002", "N006", "N008", "N011", "N016"}
    demo = [row for row in news if row["id"] in demo_ids]
    assert len(news) == 150 and len(pairs) == 300 and len(demo) == 6
    assert len({row["id"] for row in news}) == len(news)
    assert len({row["text"] for row in news}) == len(news)
    fields = ["id", "title", "text", "group_id", "version"]
    write_csv(data_dir / "news.csv", news, fields)
    write_csv(data_dir / "known_pairs.csv", pairs, ["id_a", "id_b", "group_id"])
    write_csv(data_dir / "demo_news.csv", demo, fields)
    print(f"Noticias generadas: {len(news)}")
    print(f"Grupos de noticias: {len(EVENTS)}")
    print(f"Parejas conocidas: {len(pairs)}")
    print(f"Noticias de demostracion: {len(demo)}")
    print(f"Archivos guardados en: {data_dir}")


if __name__ == "__main__":
    main()
