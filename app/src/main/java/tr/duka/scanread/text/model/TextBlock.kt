package tr.duka.scanread.text.model

/**
 * A group of lines that belong together (e.g. a caption or a speech balloon).
 *
 * @property sourceText lines joined exactly as recognized.
 * @property text normalized text, ready for translation.
 * @property isAllCaps the source was written in capitals; translations should be rendered the same way.
 */
data class TextBlock(
    val lines: List<TextLine>,
    val box: Box,
    val sourceText: String,
    val text: String,
    val isAllCaps: Boolean,
) {
    /**
     * Height of a line (px), used to size the translation. Never more than the median
     * line, so a logo or watermark that OCR merged into one line does not inflate the whole block,
     * and widely spaced lines do not make the translation larger than the original letters.
     */
    val linePitch: Float
        get() {
            val pitch = box.height.toFloat() / lines.size
            val heights = lines.map(TextLine::textHeight).sorted()
            val median = heights.getOrNull(heights.size / 2)?.takeIf { it > 0 } ?: return pitch
            return minOf(pitch, median.toFloat())
        }
}
