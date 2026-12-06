"""Click-to-play chess board for the local bot."""

from datetime import datetime
from pathlib import Path
import tkinter as tk
from tkinter import simpledialog

import chess
import chess.pgn


CELL = 62
MARGIN = 24
SIZE = 8 * CELL + 2 * MARGIN
PLAYED_GAMES = Path(__file__).with_name("played_games")


class BoardView:
    def __init__(self, root, bot, color):
        self.root, self.bot = root, bot
        self.pending = None

        root.title("Group 24 Chess")
        root.resizable(False, False)
        root.configure(bg="#202927")
        controls = tk.Frame(root, background="#202927")
        controls.pack(fill="x", padx=MARGIN, pady=(10, 0))
        tk.Button(controls, text="New game as White",
                  command=lambda: self.new_game(chess.WHITE)).pack(side="left")
        tk.Button(controls, text="New game as Black",
                  command=lambda: self.new_game(chess.BLACK)).pack(side="left", padx=(8, 0))
        self.canvas = tk.Canvas(root, width=SIZE, height=SIZE, bg="#202927", highlightthickness=0)
        self.canvas.pack()
        self.canvas.bind("<Button-1>", self.click)
        self.status = tk.Label(root, bg="#202927", fg="#f5f2e7", font=("Helvetica", 15), pady=10)
        self.status.pack(fill="x")
        self.new_game(color)

    def new_game(self, color):
        if self.pending is not None:
            self.root.after_cancel(self.pending)
            self.pending = None
        self.board = chess.Board()
        self.color = color
        self.selected = None
        self.last_move_text = ""
        self.game_path = None
        self.save_error = False
        self.files = tuple(range(8) if color else range(7, -1, -1))
        self.ranks = tuple(range(7, -1, -1) if color else range(8))
        self.refresh()
        if self.board.turn != self.color:
            self.pending = self.root.after(50, self.bot_turn)

    def push(self, move):
        self.board.push(move)
        game = chess.pgn.Game.from_board(self.board)
        game.headers["Event"] = "Group 24 local play"
        game.headers["White"] = "Human" if self.color else "Group 24 Bot"
        game.headers["Black"] = "Group 24 Bot" if self.color else "Human"
        try:
            if self.game_path is None:
                PLAYED_GAMES.mkdir(parents=True, exist_ok=True)
                stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
                self.game_path = PLAYED_GAMES / f"{stamp}.pgn"
            temporary = self.game_path.with_suffix(".tmp")
            temporary.write_text(str(game) + "\n", encoding="utf-8")
            temporary.replace(self.game_path)
        except OSError:
            self.save_error = True
        else:
            self.save_error = False

    def refresh(self):
        self.canvas.delete("all")
        last = self.board.peek() if self.board.move_stack else None
        destinations = {move.to_square for move in self.board.legal_moves
                        if move.from_square == self.selected}
        for row, rank in enumerate(self.ranks):
            y = MARGIN + row * CELL
            self.canvas.create_text(13, y + CELL / 2, text=str(rank + 1),
                                    fill="#e5ded0", font=("Helvetica", 12))
            for column, file in enumerate(self.files):
                x = MARGIN + column * CELL
                square = chess.square(file, rank)
                light = (file + rank) % 2 == 1
                fill = "#e7d8bb" if light else "#66817a"
                if last and square in (last.from_square, last.to_square):
                    fill = "#b8ca87" if light else "#8ca65d"
                if square == self.selected:
                    fill = "#e5bd61"
                self.canvas.create_rectangle(x, y, x + CELL, y + CELL, fill=fill, width=0)
                piece = self.board.piece_at(square)
                if piece:
                    center_x, center_y = x + CELL / 2, y + CELL / 2
                    symbol = piece.unicode_symbol(invert_color=piece.color)
                    font = ("Apple Symbols", 53)
                    if piece.color:
                        for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                            self.canvas.create_text(center_x + dx, center_y + dy, text=symbol,
                                                    fill="#354640", font=font)
                    self.canvas.create_text(center_x, center_y, text=symbol,
                                            fill="#fff8e8" if piece.color else "#192321",
                                            font=font)
                if square in destinations:
                    self.canvas.create_oval(x + 25, y + 25, x + 37, y + 37,
                                            fill="#314f45", outline="#f5f2e7")
                if row == 7:
                    self.canvas.create_text(x + CELL / 2, SIZE - 11, text=chess.FILE_NAMES[file],
                                            fill="#e5ded0", font=("Helvetica", 12))

        outcome = self.board.outcome()
        if outcome is not None:
            ending = outcome.termination.name.lower().replace("_", " ")
            message = ("Draw" if outcome.winner is None else
                       f"{chess.COLOR_NAMES[outcome.winner].capitalize()} wins")
            message = f"{message} by {ending}"
        elif self.board.turn == self.color:
            message = "Your turn · Check" if self.board.is_check() else "Your turn · Select a piece"
        else:
            message = "Bot is thinking…"
        if self.last_move_text:
            message = f"{self.last_move_text} · {message}"
        if self.save_error:
            message += " · Game save unavailable"
        self.status.configure(text=message)

    def click(self, event):
        if self.board.turn != self.color or self.board.is_game_over():
            return
        row = (event.y - MARGIN) // CELL
        column = (event.x - MARGIN) // CELL
        if not (0 <= row < 8 and 0 <= column < 8):
            return
        square = chess.square(self.files[column], self.ranks[row])
        moves = [move for move in self.board.legal_moves
                 if move.from_square == self.selected and move.to_square == square]
        if not moves:
            piece = self.board.piece_at(square)
            self.selected = square if piece and piece.color == self.color and square != self.selected else None
            self.refresh()
            return
        if len(moves) > 1:
            choice = simpledialog.askstring("Promote pawn", "Choose q, r, b or n", parent=self.root)
            if choice is None:
                return
            moves = [move for move in moves if move.uci()[-1] == choice.strip().lower()]
            if not moves:
                self.status.configure(text="Choose q, r, b or n to promote")
                return
        self.last_move_text = f"You played {self.board.san(moves[0])}"
        self.push(moves[0])
        self.selected = None
        self.refresh()
        if not self.board.is_game_over():
            self.pending = self.root.after(30, self.bot_turn)

    def bot_turn(self):
        self.pending = None
        legal = [move.uci() for move in self.board.legal_moves]
        move = chess.Move.from_uci(self.bot.select_move(self.board, legal))
        self.last_move_text = f"Bot played {self.board.san(move)}"
        self.push(move)
        self.refresh()


def open_board(bot, color):
    root = tk.Tk()
    BoardView(root, bot, color)
    root.mainloop()
