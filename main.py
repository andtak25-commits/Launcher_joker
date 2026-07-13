import os
import sys

os.environ["KMP_DUPLICATE_LIB_OK"] = "True"

from PyQt6.QtCore import QObject, Qt, pyqtSignal
from PyQt6.QtGui import QFont, QTextCursor
from PyQt6.QtWidgets import (
    QApplication,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from capture import LoopbackCapture
from pipeline import SpeechPipeline, StreamSegment

MAX_DOCUMENT_BLOCKS = 400


class SignalBridge(QObject):
    status = pyqtSignal(str)
    line_ready = pyqtSignal(object)
    error = pyqtSignal(str)


class StreamingTextPane(QTextEdit):
    def __init__(self, placeholder: str, bg: str, fg: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setReadOnly(True)
        self.setPlaceholderText(placeholder)
        self.setFont(QFont("Segoe UI", 12))
        self.setStyleSheet(
            f"QTextEdit {{ background: {bg}; color: {fg}; border: none; padding: 12px; }}"
        )
        self._live_line_start: int | None = None

    def begin_live_line(self) -> None:
        cursor = self.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        if self.toPlainText():
            cursor.insertBlock()
        self._live_line_start = cursor.position()
        self.setTextCursor(cursor)

    def update_live_line(self, text: str) -> None:
        if self._live_line_start is None:
            self.begin_live_line()

        cursor = self.textCursor()
        cursor.setPosition(self._live_line_start)
        cursor.movePosition(QTextCursor.MoveOperation.End, QTextCursor.MoveMode.KeepAnchor)
        cursor.insertText(text)
        self.setTextCursor(cursor)
        self._trim_document()
        self.ensureCursorVisible()

    def finalize_live_line(self, text: str) -> None:
        if self._live_line_start is None:
            self.begin_live_line()
        self.update_live_line(text)
        self._live_line_start = None
        self._trim_document()
        self.ensureCursorVisible()

    def append_final_line(self, text: str) -> None:
        if not text:
            return
        cursor = self.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        if self.toPlainText():
            cursor.insertBlock()
        cursor.insertText(text)
        self.setTextCursor(cursor)
        self._live_line_start = None
        self._trim_document()
        self.ensureCursorVisible()

    def clear_all(self) -> None:
        self.clear()
        self._live_line_start = None

    def _trim_document(self) -> None:
        doc = self.document()
        trimmed = False
        while doc.blockCount() > MAX_DOCUMENT_BLOCKS:
            cursor = QTextCursor(doc.firstBlock())
            cursor.select(QTextCursor.SelectionType.BlockUnderCursor)
            cursor.removeSelectedText()
            cursor.deleteChar()
            trimmed = True
        if trimmed:
            self._live_line_start = None


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Переводчик звука с компьютера EN → RU")
        self.resize(960, 680)
        self.setMinimumSize(760, 540)

        self._bridge = SignalBridge()
        self._capture: LoopbackCapture | None = None
        self._pipeline: SpeechPipeline | None = None
        self._running = False
        self._line_number = 0

        self._build_ui()
        self._connect_signals()

    def _build_ui(self) -> None:
        root = QWidget()
        self.setCentralWidget(root)
        layout = QVBoxLayout(root)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(10)

        title = QLabel("Захват звука с компьютера → потоковое распознавание EN → перевод RU")
        title.setStyleSheet("font-size: 14px; font-weight: 600;")
        layout.addWidget(title)

        self.status_label = QLabel("Нажмите «Старт», чтобы начать слушать звук с ПК.")
        self.status_label.setStyleSheet("color: #64748B;")
        layout.addWidget(self.status_label)

        controls = QHBoxLayout()
        self.start_button = QPushButton("Старт")
        self.stop_button = QPushButton("Стоп")
        self.clear_button = QPushButton("Очистить")
        self.stop_button.setEnabled(False)

        for button in (self.start_button, self.stop_button, self.clear_button):
            button.setMinimumHeight(34)
            controls.addWidget(button)

        controls.addStretch()
        layout.addLayout(controls)

        panes = QHBoxLayout()
        panes.setSpacing(12)

        english_box = QVBoxLayout()
        english_box.addWidget(QLabel("English (поток)"))
        self.english_pane = StreamingTextPane("Здесь появится английский текст...", "#111827", "#E5E7EB")
        english_box.addWidget(self.english_pane)
        panes.addLayout(english_box)

        russian_box = QVBoxLayout()
        russian_box.addWidget(QLabel("Русский (поток)"))
        self.russian_pane = StreamingTextPane("Здесь появится русский перевод...", "#0F172A", "#F8FAFC")
        russian_box.addWidget(self.russian_pane)
        panes.addLayout(russian_box)

        layout.addLayout(panes, stretch=1)

        hint = QLabel("Расшифровка большими абзацами, вывод — пронумерованными строками EN/RU. Нужен интернет.")
        hint.setStyleSheet("color: #94A3B8; font-size: 11px;")
        layout.addWidget(hint)

        self.start_button.clicked.connect(self.start)
        self.stop_button.clicked.connect(self.stop)
        self.clear_button.clicked.connect(self.clear_text)

    def _connect_signals(self) -> None:
        self._bridge.status.connect(self._on_status)
        self._bridge.line_ready.connect(self._on_line_ready)
        self._bridge.error.connect(self._on_error)

    def _on_status(self, text: str) -> None:
        self.status_label.setText(text)

    def _format_line(self, number: int, text: str) -> str:
        return f"{number}. {text}"

    def _on_line_ready(self, segment: StreamSegment) -> None:
        self._line_number += 1
        number = self._line_number

        self.english_pane.append_final_line(self._format_line(number, segment.english))
        self.russian_pane.append_final_line(self._format_line(number, segment.russian or "—"))

    def _on_error(self, text: str) -> None:
        QMessageBox.critical(self, "Ошибка", text)

    def clear_text(self) -> None:
        self.english_pane.clear_all()
        self.russian_pane.clear_all()
        self._line_number = 0

    def start(self) -> None:
        if self._running:
            return

        try:
            self._pipeline = SpeechPipeline(
                on_line=lambda segment: self._bridge.line_ready.emit(segment),
                on_status=lambda text: self._bridge.status.emit(text),
            )
            self._capture = LoopbackCapture(on_paragraph=self._pipeline.try_enqueue)
            self._pipeline.start()
            self._capture.start()
        except Exception as exc:
            self._bridge.error.emit(str(exc))
            self._cleanup_workers()
            return

        self._running = True
        self.start_button.setEnabled(False)
        self.stop_button.setEnabled(True)
        device = self._capture.device_name if self._capture else "устройство по умолчанию"
        self.status_label.setText(f"Слушаю: {device}")

    def stop(self) -> None:
        if not self._running:
            return
        self._cleanup_workers()
        self._running = False
        self.start_button.setEnabled(True)
        self.stop_button.setEnabled(False)
        self.status_label.setText("Остановлено. Нажмите «Старт», чтобы продолжить.")

    def _cleanup_workers(self) -> None:
        if self._capture is not None:
            self._capture.close()
            self._capture = None
        if self._pipeline is not None:
            self._pipeline.stop()
            self._pipeline = None

    def closeEvent(self, event) -> None:
        self._cleanup_workers()
        super().closeEvent(event)


def main() -> None:
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
