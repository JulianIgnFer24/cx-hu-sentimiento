-- CX-HU · base de datos de comentarios de pacientes clasificados por sentimiento y por temas (causas raíz).
-- MariaDB 10.11 / MySQL 8, InnoDB, utf8mb4. Diseño en tercera forma normal:
--   * cada hecho se guarda una sola vez (catálogos para canal, sentimiento, modelo y tema);
--   * los atributos dependen solo de la clave de su tabla (las probabilidades y las observaciones de un
--     análisis van en tablas hijas, no en columnas repetidas ni en listas dentro de un campo);
--   * los totales (cantidad de menciones por tema, etc.) no se guardan: se calculan con vistas.

CREATE DATABASE IF NOT EXISTS cxhu CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
USE cxhu;

-- Catálogos ------------------------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS canal (
    id      TINYINT UNSIGNED NOT NULL AUTO_INCREMENT,
    codigo  VARCHAR(20)  NOT NULL,          -- web, whatsapp, ...
    nombre  VARCHAR(60)  NOT NULL,
    PRIMARY KEY (id),
    UNIQUE KEY uq_canal_codigo (codigo)
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS sentimiento (
    id      TINYINT UNSIGNED NOT NULL,      -- 0, 1, 2: el mismo orden que la salida del modelo
    codigo  CHAR(3)      NOT NULL,          -- NEG, NEU, POS
    nombre  VARCHAR(20)  NOT NULL,
    PRIMARY KEY (id),
    UNIQUE KEY uq_sentimiento_codigo (codigo)
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS modelo (
    id          SMALLINT UNSIGNED NOT NULL AUTO_INCREMENT,
    nombre      VARCHAR(80)  NOT NULL,      -- p. ej. gemma-4-e4b-it + QLoRA
    adaptador   VARCHAR(255) NOT NULL,      -- carpeta del adaptador LoRA
    activo      BOOLEAN      NOT NULL DEFAULT FALSE,
    creado_en   DATETIME     NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (id),
    UNIQUE KEY uq_modelo (nombre, adaptador)
) ENGINE=InnoDB;

-- Taxonomía de temas (crece con cada causa nueva que propone el modelo) -------------------------------

CREATE TABLE IF NOT EXISTS tema (
    id          INT UNSIGNED NOT NULL AUTO_INCREMENT,
    codigo      VARCHAR(60)  NOT NULL,      -- snake_case neutro: tiempo_espera
    nombre      VARCHAR(80)  NOT NULL,      -- para mostrar: Tiempo espera
    definicion  VARCHAR(500) NOT NULL,
    creado_en   DATETIME     NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (id),
    UNIQUE KEY uq_tema_codigo (codigo)
) ENGINE=InnoDB;

-- Nombres propuestos por el modelo que se fusionaron con un tema existente por similitud.
CREATE TABLE IF NOT EXISTS tema_alias (
    id          INT UNSIGNED NOT NULL AUTO_INCREMENT,
    tema_id     INT UNSIGNED NOT NULL,
    alias       VARCHAR(60)  NOT NULL,
    similitud   DECIMAL(5,4) NOT NULL,      -- coseno e5 con el tema al momento de fusionar
    creado_en   DATETIME     NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (id),
    UNIQUE KEY uq_tema_alias (tema_id, alias),
    CONSTRAINT fk_alias_tema FOREIGN KEY (tema_id) REFERENCES tema (id) ON DELETE CASCADE
) ENGINE=InnoDB;

-- Comentarios y su análisis ---------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS comentario (
    id           BIGINT UNSIGNED  NOT NULL AUTO_INCREMENT,
    canal_id     TINYINT UNSIGNED NOT NULL,
    texto        TEXT             NOT NULL,
    recibido_en  DATETIME         NOT NULL DEFAULT CURRENT_TIMESTAMP,
    estado       ENUM('pendiente','procesando','analizado','revision','error') NOT NULL DEFAULT 'pendiente',
    PRIMARY KEY (id),
    KEY ix_comentario_recibido (recibido_en),
    KEY ix_comentario_estado (estado),
    CONSTRAINT fk_comentario_canal FOREIGN KEY (canal_id) REFERENCES canal (id)
) ENGINE=InnoDB;

-- Un análisis por comentario y modelo (si se cambia de modelo se puede re-analizar sin perder historia).
CREATE TABLE IF NOT EXISTS analisis (
    id              BIGINT UNSIGNED   NOT NULL AUTO_INCREMENT,
    comentario_id   BIGINT UNSIGNED   NOT NULL,
    modelo_id       SMALLINT UNSIGNED NOT NULL,
    sentimiento_id  TINYINT UNSIGNED  NOT NULL,     -- sentimiento general (con el adaptador)
    intentos        TINYINT UNSIGNED  NOT NULL DEFAULT 1,
    duracion_ms     INT UNSIGNED      NOT NULL,
    -- ¿El comentario habla del hospital? NULL = no se pudo decidir (análisis en revisión).
    -- FALSE = "No aplica": se guarda el sentimiento pero no cuenta en el panel ni genera temas.
    aplica           BOOLEAN          NULL,
    motivo_no_aplica VARCHAR(300)     NULL,
    -- Respuesta cruda del LLM de temas cuando no pasó la validación (para revisarla a mano).
    respuesta_modelo MEDIUMTEXT       NULL,
    analizado_en    DATETIME          NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (id),
    UNIQUE KEY uq_analisis (comentario_id, modelo_id),
    KEY ix_analisis_sentimiento (sentimiento_id),
    CONSTRAINT ck_analisis_motivo CHECK (aplica IS NOT FALSE OR motivo_no_aplica IS NOT NULL),
    CONSTRAINT fk_analisis_comentario  FOREIGN KEY (comentario_id)  REFERENCES comentario (id) ON DELETE CASCADE,
    CONSTRAINT fk_analisis_modelo      FOREIGN KEY (modelo_id)      REFERENCES modelo (id),
    CONSTRAINT fk_analisis_sentimiento FOREIGN KEY (sentimiento_id) REFERENCES sentimiento (id)
) ENGINE=InnoDB;

CREATE TABLE IF NOT EXISTS analisis_probabilidad (
    analisis_id     BIGINT UNSIGNED  NOT NULL,
    sentimiento_id  TINYINT UNSIGNED NOT NULL,
    probabilidad    DECIMAL(6,5)     NOT NULL,
    PRIMARY KEY (analisis_id, sentimiento_id),
    CONSTRAINT fk_prob_analisis    FOREIGN KEY (analisis_id)    REFERENCES analisis (id) ON DELETE CASCADE,
    CONSTRAINT fk_prob_sentimiento FOREIGN KEY (sentimiento_id) REFERENCES sentimiento (id),
    CONSTRAINT ck_prob CHECK (probabilidad BETWEEN 0 AND 1)
) ENGINE=InnoDB;

-- Bases creadas antes de agregar la columna.
ALTER TABLE analisis ADD COLUMN IF NOT EXISTS respuesta_modelo MEDIUMTEXT NULL AFTER motivo_no_aplica;

-- Problemas que encontró la validación en código (el comentario queda en estado 'revision').
CREATE TABLE IF NOT EXISTS analisis_observacion (
    id           BIGINT UNSIGNED NOT NULL AUTO_INCREMENT,
    analisis_id  BIGINT UNSIGNED NOT NULL,
    detalle      VARCHAR(500)    NOT NULL,
    PRIMARY KEY (id),
    CONSTRAINT fk_obs_analisis FOREIGN KEY (analisis_id) REFERENCES analisis (id) ON DELETE CASCADE
) ENGINE=InnoDB;

-- Cada aspecto que el comentario menciona: tema, polaridad propia y evidencia literal.
CREATE TABLE IF NOT EXISTS mencion (
    id              BIGINT UNSIGNED  NOT NULL AUTO_INCREMENT,
    analisis_id     BIGINT UNSIGNED  NOT NULL,
    tema_id         INT UNSIGNED     NOT NULL,
    sentimiento_id  TINYINT UNSIGNED NOT NULL,      -- polaridad de la mención
    evidencia       VARCHAR(1000)    NOT NULL,
    confianza       ENUM('alta','media','baja') NULL,
    origen          ENUM('existente','nueva','fusionada') NOT NULL,
    PRIMARY KEY (id),
    KEY ix_mencion_tema (tema_id, sentimiento_id),
    CONSTRAINT fk_mencion_analisis    FOREIGN KEY (analisis_id)    REFERENCES analisis (id) ON DELETE CASCADE,
    CONSTRAINT fk_mencion_tema        FOREIGN KEY (tema_id)        REFERENCES tema (id),
    CONSTRAINT fk_mencion_sentimiento FOREIGN KEY (sentimiento_id) REFERENCES sentimiento (id)
) ENGINE=InnoDB;

-- Datos fijos -----------------------------------------------------------------------------------------

INSERT IGNORE INTO sentimiento (id, codigo, nombre) VALUES (0, 'NEG', 'Negativo'), (1, 'NEU', 'Neutro'), (2, 'POS', 'Positivo');
INSERT IGNORE INTO canal (codigo, nombre) VALUES ('web', 'Formulario web'), ('whatsapp', 'WhatsApp');

-- Vistas (derivadas, no se guardan) -------------------------------------------------------------------

-- Análisis vigente de cada comentario: el del modelo activo.
-- Ojo: MariaDB fija las columnas de `a.*` al crear la vista; si se agrega una columna a `analisis`, recrearla.
CREATE OR REPLACE VIEW v_analisis_vigente AS
SELECT a.* FROM analisis a JOIN modelo m ON m.id = a.modelo_id AND m.activo;

CREATE OR REPLACE VIEW v_tema_resumen AS
SELECT t.id, t.codigo, t.nombre, t.definicion, t.creado_en,
       COUNT(me.id)                         AS menciones,
       COALESCE(SUM(s.codigo = 'NEG'), 0)   AS negativas,
       COALESCE(SUM(s.codigo = 'NEU'), 0)   AS neutras,
       COALESCE(SUM(s.codigo = 'POS'), 0)   AS positivas
FROM tema t
LEFT JOIN mencion me ON me.tema_id = t.id
     AND me.analisis_id IN (SELECT id FROM v_analisis_vigente)
LEFT JOIN sentimiento s ON s.id = me.sentimiento_id
GROUP BY t.id, t.codigo, t.nombre, t.definicion, t.creado_en;
