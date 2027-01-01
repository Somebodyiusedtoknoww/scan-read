package tr.duka.scanread.render

import tr.duka.scanread.image.EnclosedRegionMap
import tr.duka.scanread.text.model.Box
import tr.duka.scanread.text.model.TextBlock
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

/**
 * Decides how each block is covered and where its translation goes.
 *
 * A block that alone occupies an enclosed area (a speech balloon) gets the whole balloon: the
 * interior is repainted with the balloon's own color (which also hides text OCR missed). Other
 * blocks get a rounded rectangle in the color around the text. Either way the translation stays
 * within the original text's box.
 */
class BlockSurfacePlanner(
    private val regions: EnclosedRegionMap,
    private val pixels: IntArray,
    private val width: Int,
    private val height: Int,
    private val config: Config = Config(),
) {
    data class Config(
        /** A shape much larger than its text (e.g. a whole white panel) is not treated as a balloon. */
        val maxShapeToTextAreaRatio: Float = 30f,
        /**
         * Text sits near the middle of a balloon. A larger offset (relative to the shape size) means
         * the area is not a closed balloon, e.g. an open balloon leaking into the panel background.
         */
        val maxTextOffsetRatio: Float = 0.22f,
        /** Above this share of enclosed dark content the area holds artwork, not just text. */
        val maxHoleRatio: Float = 0.4f,
        /** Padding (px) of rectangular covers around the original text. */
        val boxPadding: Int = 4,
        /** Width (px) of the ring around the text sampled for the cover color. */
        val colorSampleRing: Int = 3,
    )

    fun plan(blocks: List<TextBlock>): List<BlockSurface> {
        val blockRegions = blocks.map(::dominantEnclosedRegion)
        val blocksPerRegion = blockRegions.filterNotNull().groupingBy { it }.eachCount()
        return blocks.mapIndexed { index, block ->
            val region = blockRegions[index]
            val balloon = if (region != null && blocksPerRegion[region] == 1) balloonSurface(block, region) else null
            balloon ?: boxSurface(block)
        }
    }

    /** The enclosed area most lines of [block] sit in, if at least half of them do. */
    private fun dominantEnclosedRegion(block: TextBlock): Int? {
        val ids = block.lines.mapNotNull { regions.regionOf(it.box)?.takeIf { r -> r.isEnclosed }?.id }
        val (id, count) = ids.groupingBy { it }.eachCount().maxByOrNull { it.value } ?: return null
        return id.takeIf { count * 2 >= block.lines.size }
    }

    private fun balloonSurface(block: TextBlock, region: Int): BlockSurface? {
        val shape = regions.shapeOf(region)
        val textArea = block.box.width.toLong() * block.box.height
        if (textArea <= 0 || shape.area > textArea * config.maxShapeToTextAreaRatio) return null
        if (shape.holeRatio > config.maxHoleRatio) return null

        val bounds = shape.bounds
        val offsetX = abs(block.box.centerX - bounds.centerX).toFloat() / bounds.width
        val offsetY = abs(block.box.centerY - bounds.centerY).toFloat() / bounds.height
        if (offsetX > config.maxTextOffsetRatio || offsetY > config.maxTextOffsetRatio) return null

        // Letters touching the outline are not enclosed by the light area; cover the OCR lines too.
        val mask = shape.mask.copyOf()
        for (line in block.lines) {
            val cover = line.box.expand(LINE_COVER_MARGIN, LINE_COVER_MARGIN).intersect(bounds)
            for (y in cover.top until cover.bottom) {
                for (x in cover.left until cover.right) mask[(y - bounds.top) * bounds.width + (x - bounds.left)] = true
            }
        }
        return BlockSurface(
            textArea = block.box,
            fillBounds = bounds,
            fillMask = mask,
            fillColor = shape.color,
            textColor = textColorOf(block, shape.color),
        )
    }

    private fun boxSurface(block: TextBlock): BlockSurface {
        val original = block.box.expand(config.boxPadding, config.boxPadding).intersect(Box(0, 0, width, height))
        val color = dominantRingColor(original)
        return BlockSurface(
            textArea = block.box,
            fillBounds = original,
            fillMask = null,
            fillColor = color,
            textColor = textColorOf(block, color),
        )
    }

    /**
     * The original lettering's color when it is clearly colored (red shouting, a blue caption),
     * so the translation keeps its tone; otherwise black or white, whichever contrasts with [fill].
     *
     * Uses the pixels inside the text lines that differ most from [fill], which skips the blended
     * pixels along letter edges.
     */
    private fun textColorOf(block: TextBlock, fill: Int): Int {
        val fallback = contrastingTextColor(fill)
        val ink = ArrayList<Int>()
        for (line in block.lines) {
            val box = line.box.intersect(Box(0, 0, width, height))
            for (y in box.top until box.bottom) {
                for (x in box.left until box.right) {
                    val argb = pixels[y * width + x]
                    if (colorDistance(argb, fill) > MIN_INK_DISTANCE) ink += argb
                }
            }
        }
        if (ink.size < MIN_INK_PIXELS) return fallback

        val distances = ink.map { colorDistance(it, fill) }.sorted()
        val cutoff = distances[(distances.size * FAR_INK_QUANTILE).toInt().coerceAtMost(distances.size - 1)]
        val far = ink.filter { colorDistance(it, fill) >= cutoff }
        fun medianChannel(shift: Int) = far.map { it shr shift and 0xFF }.sorted()[far.size / 2]
        val red = medianChannel(16)
        val green = medianChannel(8)
        val blue = medianChannel(0)
        val color = (0xFF shl 24) or (red shl 16) or (green shl 8) or blue

        val saturation = maxOf(red, green, blue) - minOf(red, green, blue)
        val contrast = abs(luminance(color) - luminance(fill))
        return if (saturation >= MIN_TEXT_SATURATION && contrast >= MIN_TEXT_CONTRAST) color else fallback
    }

    private fun colorDistance(a: Int, b: Int): Int =
        abs((a shr 16 and 0xFF) - (b shr 16 and 0xFF)) +
            abs((a shr 8 and 0xFF) - (b shr 8 and 0xFF)) +
            abs((a and 0xFF) - (b and 0xFF))

    /**
     * Most common (quantized) color in a thin ring just outside [box]: the background around the
     * text. Unlike an average, nearby outlines do not tint it gray.
     */
    private fun dominantRingColor(box: Box): Int {
        val ring = config.colorSampleRing
        // Per quantized color: pixel count and channel sums, to return the bucket's true average.
        val buckets = HashMap<Int, LongArray>()
        for (y in max(0, box.top - ring) until min(height, box.bottom + ring)) {
            for (x in max(0, box.left - ring) until min(width, box.right + ring)) {
                if (box.contains(x, y)) continue
                val argb = pixels[y * width + x]
                val bucket = buckets.getOrPut(quantize(argb)) { LongArray(4) }
                bucket[0]++
                bucket[1] += (argb shr 16 and 0xFF).toLong()
                bucket[2] += (argb shr 8 and 0xFF).toLong()
                bucket[3] += (argb and 0xFF).toLong()
            }
        }
        val (count, red, green, blue) = buckets.values.maxByOrNull { it[0] } ?: return WHITE
        return (0xFF shl 24) or ((red / count).toInt() shl 16) or ((green / count).toInt() shl 8) or (blue / count).toInt()
    }

    private fun quantize(argb: Int): Int =
        ((argb shr 16 and 0xFF) / QUANT shl 8) or ((argb shr 8 and 0xFF) / QUANT shl 4) or ((argb and 0xFF) / QUANT)

    companion object {
        const val WHITE = -0x1
        const val NEAR_BLACK = -0xeeeeef // #FF111111

        /** Dark text on light backgrounds, white text on dark ones. */
        fun contrastingTextColor(background: Int): Int =
            if (luminance(background) >= LIGHT_BACKGROUND_LUMINANCE) NEAR_BLACK else WHITE

        private fun luminance(argb: Int): Int {
            val r = argb shr 16 and 0xFF
            val g = argb shr 8 and 0xFF
            val b = argb and 0xFF
            return (r * 299 + g * 587 + b * 114) / 1000
        }

        private const val LIGHT_BACKGROUND_LUMINANCE = 128
        private const val LINE_COVER_MARGIN = 2
        private const val QUANT = 16

        /** Summed channel difference from the fill above which a pixel counts as lettering. */
        private const val MIN_INK_DISTANCE = 120
        private const val MIN_INK_PIXELS = 40
        /** Only the pixels farthest from the fill (top 30%) are averaged; edges are blended. */
        private const val FAR_INK_QUANTILE = 0.7f
        /** Gray, black and white lettering keeps the default colors; JPEG noise stays below this. */
        private const val MIN_TEXT_SATURATION = 24
        private const val MIN_TEXT_CONTRAST = 60
    }
}
