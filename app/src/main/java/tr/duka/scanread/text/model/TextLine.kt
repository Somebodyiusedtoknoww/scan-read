package tr.duka.scanread.text.model

/**
 * A single line of text as returned by OCR.
 *
 * @property textHeight height from the top of capitals to the bottom of descenders, if known better
 * than by [box].
 * @property words the words of the line with their positions, when the OCR engine provides them.
 */
data class TextLine(
    val text: String,
    val box: Box,
    val words: List<TextWord> = emptyList(),
    val textHeight: Int = box.height,
)
