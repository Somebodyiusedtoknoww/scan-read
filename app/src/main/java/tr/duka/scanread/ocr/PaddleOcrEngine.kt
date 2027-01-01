package tr.duka.scanread.ocr

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.res.AssetManager
import android.graphics.Bitmap
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.withContext
import tr.duka.scanread.pipeline.ScreenTextAnalyzer
import tr.duka.scanread.text.TextBlockBuilder
import tr.duka.scanread.text.TextBlockGrouper
import tr.duka.scanread.text.model.Box
import tr.duka.scanread.text.model.TextLine
import tr.duka.scanread.text.model.TextWord
import java.nio.FloatBuffer
import kotlin.math.abs
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/** [OcrEngine] for Russian, backed by the bundled PaddleOCR PP-OCRv5 mobile models. */
class PaddleOcrEngine(private val assets: AssetManager) : OcrEngine {

    private val environment = OrtEnvironment.getEnvironment()
    private val detector = lazy { load("ocr/det.onnx") }
    private val recognizer = lazy { load("ocr/eslav_rec.onnx") }

    // Class 0 is the CTC blank; the space comes after the dictionary.
    private val characters by lazy {
        listOf("") + assets.open("ocr/eslav_dict.txt").bufferedReader().use { it.readLines() } + " "
    }

    override suspend fun recognize(bitmap: Bitmap): List<TextLine> = withContext(Dispatchers.Default) {
        detect(bitmap).mapNotNull { box ->
            ensureActive()
            read(bitmap, box)
        }
    }

    @Synchronized
    private fun detect(bitmap: Bitmap): List<Box> {
        val scale = min(1f, MAX_DETECTION_SIDE / max(bitmap.width, bitmap.height))
        val width = max(32, (bitmap.width * scale / 32).roundToInt() * 32)
        val height = max(32, (bitmap.height * scale / 32).roundToInt() * 32)
        val input = Bitmap.createScaledBitmap(bitmap, width, height, true)
        val map = run(detector.value, input, DETECTION_MEAN, DETECTION_STD)
        return joinPieces(findTextBoxes(map, width, height)).map {
            Box(
                left = it.left * bitmap.width / width,
                top = it.top * bitmap.height / height,
                right = it.right * bitmap.width / width,
                bottom = it.bottom * bitmap.height / height,
            )
        }
    }

    @Synchronized
    private fun read(bitmap: Bitmap, box: Box): TextLine? {
        val crop = Bitmap.createBitmap(bitmap, box.left, box.top, box.width, box.height)
        val width = max(LINE_HEIGHT, LINE_HEIGHT * box.width / box.height)
        val input = Bitmap.createScaledBitmap(crop, width, LINE_HEIGHT, true)
        val scores = run(recognizer.value, input, RECOGNITION_MEAN, RECOGNITION_STD)
        val line = decodeLine(scores, characters, box) ?: return null
        val pixels = IntArray(crop.width * crop.height)
        crop.getPixels(pixels, 0, crop.width, 0, 0, crop.width, crop.height)
        return fitToLetters(line, pixels)
    }

    private fun run(session: OrtSession, bitmap: Bitmap, mean: FloatArray, std: FloatArray): FloatArray {
        val size = bitmap.width * bitmap.height
        val pixels = IntArray(size)
        bitmap.getPixels(pixels, 0, bitmap.width, 0, 0, bitmap.width, bitmap.height)
        // Planar blue, green, red: the models were trained on BGR images.
        val data = FloatArray(size * 3)
        for (channel in 0..2) for (i in 0 until size) {
            data[channel * size + i] = ((pixels[i] shr (channel * 8) and 0xFF) / 255f - mean[channel]) / std[channel]
        }
        val shape = longArrayOf(1, 3, bitmap.height.toLong(), bitmap.width.toLong())
        return OnnxTensor.createTensor(environment, FloatBuffer.wrap(data), shape).use { tensor ->
            session.run(mapOf("x" to tensor)).use { result ->
                val output = (result[0] as OnnxTensor).floatBuffer
                FloatArray(output.remaining()).also(output::get)
            }
        }
    }

    private fun load(path: String): OrtSession =
        environment.createSession(assets.open(path).use { it.readBytes() })

    @Synchronized
    override fun close() {
        listOf(detector, recognizer).filter { it.isInitialized() }.forEach { it.value.close() }
    }

    internal companion object {
        private const val MAX_DETECTION_SIDE = 1600f
        private const val LINE_HEIGHT = 48
        private const val PIXEL_THRESHOLD = 0.3f
        private const val BOX_THRESHOLD = 0.6f
        private const val UNCLIP_RATIO = 1.6f
        private const val MIN_TEXT_SCORE = 0.5f
        private val DETECTION_MEAN = floatArrayOf(0.485f, 0.456f, 0.406f)
        private val DETECTION_STD = floatArrayOf(0.229f, 0.224f, 0.225f)
        private val RECOGNITION_MEAN = floatArrayOf(0.5f, 0.5f, 0.5f)
        private val RECOGNITION_STD = floatArrayOf(0.5f, 0.5f, 0.5f)

        /** Luminance difference from the background that makes a pixel part of a letter. */
        private const val INK_DISTANCE = 40

        /** "Все" (all) consists only of letters that also exist in Latin. */
        private val MISREAD_AS_LATIN = mapOf("Bce" to "Все", "BCE" to "ВСЕ")

        // Typical letter heights, relative to the font size.
        private const val CAPITAL = 0.71f
        private const val ACCENTED_CAPITAL = 0.9f
        private const val SMALL_LETTER = 0.53f
        private const val DESCENDER = 0.21f

        /** How much likelier (natural log, per letter) a word must be in Latin letters to be read as Latin. */
        private const val LATIN_MARGIN = 2.0

        /**
         * An analyzer that skips text without Russian letters and, as line heights are exact here,
         * keeps text of different sizes apart.
         */
        fun analyzer(assets: AssetManager) = ScreenTextAnalyzer(
            PaddleOcrEngine(assets),
            TextBlockBuilder(
                grouper = TextBlockGrouper(
                    TextBlockGrouper.Config(
                        minHeightRatio = 0.8f,
                        minStackedHeightRatio = 0.8f,
                        minSameRegionHeightRatio = 0.8f,
                        maxSameRegionGapRatio = 0.9f,
                    ),
                ),
                isWanted = { text -> text.count { isRussian(it.toString()) } >= 2 },
            ),
        )

        /** Boxes around the connected areas of the text probability [map]. */
        fun findTextBoxes(map: FloatArray, width: Int, height: Int): List<Box> {
            val boxes = mutableListOf<Box>()
            val visited = BooleanArray(map.size)
            val stack = IntArray(map.size)
            for (start in map.indices) {
                if (visited[start] || map[start] <= PIXEL_THRESHOLD) continue
                var left = width
                var top = height
                var right = 0
                var bottom = 0
                var sum = 0f
                var count = 0
                var size = 0
                stack[size++] = start
                visited[start] = true
                while (size > 0) {
                    val pixel = stack[--size]
                    val x = pixel % width
                    val y = pixel / width
                    left = min(left, x)
                    right = max(right, x + 1)
                    top = min(top, y)
                    bottom = max(bottom, y + 1)
                    sum += map[pixel]
                    count++
                    for (ny in max(0, y - 1)..min(height - 1, y + 1)) for (nx in max(0, x - 1)..min(width - 1, x + 1)) {
                        val next = ny * width + nx
                        if (!visited[next] && map[next] > PIXEL_THRESHOLD) {
                            visited[next] = true
                            stack[size++] = next
                        }
                    }
                }
                val box = Box(left, top, right, bottom)
                if (sum / count < BOX_THRESHOLD || min(box.width, box.height) < 3) continue
                // The model marks a shrunken core of each line; grow it back to the full text.
                val margin = (box.width * box.height * UNCLIP_RATIO / (2 * (box.width + box.height))).roundToInt()
                boxes += box.expand(margin, margin).intersect(Box(0, 0, width, height))
            }
            return boxes
        }

        /** Joins overlapping boxes on the same row: the detector sometimes cuts a line into pieces. */
        fun joinPieces(boxes: List<Box>): List<Box> {
            val lines = mutableListOf<Box>()
            for (box in boxes.sortedBy { it.left }) {
                val index = lines.indexOfFirst {
                    it.horizontalOverlap(box) > 0 && -it.verticalGap(box) > 0.7f * max(it.height, box.height)
                }
                if (index < 0) lines += box else lines[index] = lines[index].union(box)
            }
            return lines
        }

        /**
         * Greedy CTC decoding; word positions follow from the time steps of their letters. The model
         * mixes alphabets within words ("Руsskий"), so each word is read as all Russian or all Latin.
         */
        fun decodeLine(scores: FloatArray, characters: List<String>, box: Box): TextLine? {
            val steps = scores.size / characters.size
            val russian = characters.indices.filter { isRussian(characters[it]) }
            val latin = characters.indices.filter { isLatin(characters[it]) }
            // Leaves out letters of other languages, such as the Ukrainian "і".
            val usable = characters.indices.filter {
                it in russian || it in latin || characters[it].none(Char::isLetter)
            }
            fun score(step: Int, character: Int) = scores[step * characters.size + character]
            fun best(step: Int, among: List<Int>) = among.maxBy { score(step, it) }

            val words = mutableListOf<TextWord>()
            val word = mutableListOf<Pair<Int, Int>>()
            var wordEnd = 0
            var scoreSum = 0f
            var letters = 0

            fun x(step: Int) = box.left + box.width * step / steps
            fun endWord() {
                if (word.isEmpty()) return
                val lettersOnly = word.filter { (_, character) -> character in russian || character in latin }
                fun total(alphabet: List<Int>) = lettersOnly.sumOf { (step, _) -> ln(score(step, best(step, alphabet)) + 1e-6) }
                val alphabet = if (total(latin) - total(russian) > LATIN_MARGIN * lettersOnly.size) latin else russian
                val text = word.joinToString("") { (step, character) ->
                    when {
                        alphabet === russian && characters[character] == "I" -> "I"
                        character in russian || character in latin -> characters[best(step, alphabet)]
                        else -> characters[character]
                    }
                }.let { if (alphabet === russian) it.replace("ЬI", "Ы").replace('I', 'И') else MISREAD_AS_LATIN[it] ?: it }
                words += TextWord(text, Box(x(word.first().first), box.top, x(wordEnd), box.bottom))
                word.clear()
            }

            var previous = 0
            for (step in 0 until steps) {
                val character = best(step, usable)
                if (characters[character] == " ") {
                    endWord()
                } else if (character != 0) {
                    wordEnd = step + 1
                    if (character != previous) {
                        word += step to character
                        scoreSum += score(step, character)
                        letters++
                    }
                }
                previous = character
            }
            endWord()
            if (letters == 0 || scoreSum / letters < MIN_TEXT_SCORE) return null
            return TextLine(words.joinToString(" ") { it.text }, box, words)
        }

        /**
         * Shrinks the loose detection box of [line] to its letters. [pixels] are those of the box.
         * The result spans capitals to descenders even if the line has none, so lines set in the
         * same font get the same [TextLine.textHeight].
         */
        fun fitToLetters(line: TextLine, pixels: IntArray): TextLine {
            val loose = line.box
            val width = loose.width
            val height = loose.height
            val luminance = IntArray(pixels.size) {
                val argb = pixels[it]
                ((argb shr 16 and 0xFF) * 299 + (argb shr 8 and 0xFF) * 587 + (argb and 0xFF) * 114) / 1000
            }
            val background = luminance.toList().groupingBy { it / 8 }.eachCount().maxBy { it.value }.key * 8 + 4
            fun isInk(x: Int, y: Int) = abs(luminance[y * width + x] - background) > INK_DISTANCE

            // From the middle outwards, so parts of neighbouring lines are left out.
            val inkRows = BooleanArray(height) { y -> (0 until width).any { isInk(it, y) } }
            fun lastInkRow(step: Int): Int {
                var last = height / 2
                var y = last
                while (y in 0 until height && abs(y - last) <= height / 10) {
                    if (inkRows[y]) last = y
                    y += step
                }
                return last
            }
            val top = lastInkRow(-1)
            val bottom = lastInkRow(1) + 1
            val text = line.text
            if ((top == 0 && bottom == height) || text.none(Char::isLetterOrDigit)) {
                // Busy background: assume the usual detection margin.
                val margin = height / 7
                return line.withBox(loose.expand(0, -margin), height - 2 * margin)
            }
            val inkColumns = (0 until width).filter { x -> (top until bottom).any { isInk(x, it) } }

            val above = when {
                text.any { it in "ЁЙ" } -> ACCENTED_CAPITAL
                text.any { it.isUpperCase() || it.isDigit() || it in "бёйфbdfhklt" } -> CAPITAL
                else -> SMALL_LETTER
            }
            val below = if (text.any { it in "друфцщДЦЩgjpqy" }) DESCENDER else 0f
            val fontSize = (bottom - top) / (above + below)
            val box = Box(
                left = loose.left + inkColumns.first(),
                top = loose.top + top - (fontSize * max(0f, CAPITAL - above)).roundToInt(),
                right = loose.left + inkColumns.last() + 1,
                bottom = loose.top + bottom + (fontSize * (DESCENDER - below)).roundToInt(),
            )
            return line.withBox(box.intersect(loose), (fontSize * (CAPITAL + DESCENDER)).roundToInt())
        }

        private fun TextLine.withBox(box: Box, textHeight: Int) = TextLine(
            text = text,
            box = box,
            words = words.map { it.copy(box = it.box.copy(top = box.top, bottom = box.bottom)) },
            textHeight = textHeight,
        )

        private fun isRussian(character: String) = character.singleOrNull()?.let { it in 'А'..'я' || it in "Ёё" } == true

        private fun isLatin(character: String) = character.singleOrNull()?.let { it in 'A'..'Z' || it in 'a'..'z' } == true
    }
}
