"""Mock chaos daemon for tokamak worker crash and hang recovery tests."""

import mmap
import os
import pathlib
import socket
import struct
import sys
import time

STATE = pathlib.Path(os.environ["BAUX_CHAOS_STATE"])
sock_path = pathlib.Path(sys.argv[sys.argv.index("--sock") + 1])
if sock_path.exists():
    sock_path.unlink()
srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
srv.bind(str(sock_path))
srv.listen(2)
while True:
    conn, _ = srv.accept()
    line = conn.recv(4096).decode().strip()
    if line == "PING":
        conn.sendall(b"PONG\n")
        conn.close()
        continue
    parts = line.split("\t")
    fd = os.open(parts[1], os.O_RDWR)
    mm = mmap.mmap(fd, pathlib.Path(parts[1]).stat().st_size, access=mmap.ACCESS_WRITE)
    os.close(fd)
    hdr = struct.unpack_from("<10Q", mm, 0)
    score_off = hdr[6]
    conn.sendall(b"OK\t8\t4096\t1\n")
    last_seq = 0
    while True:
        seq = struct.unpack_from("<Q", mm, 17 * 8)[0]
        if seq <= last_seq:
            time.sleep(0.001)
            continue
        cmd = struct.unpack_from("<Q", mm, 16 * 8)[0]
        if cmd in (2, 3):
            struct.pack_into("<Q", mm, 33 * 8, 0)
            struct.pack_into("<Q", mm, 32 * 8, seq)
            conn.close()
            mm.close()
            sys.exit(0)
        n = int(STATE.read_text()) + 1 if STATE.exists() else 1
        STATE.write_text(str(n))
        if n == 2:
            os._exit(1)
        if n in (4, 5):
            time.sleep(2.0)
        struct.pack_into("<d", mm, score_off, -10.0 - n)
        struct.pack_into("<Q", mm, 33 * 8, 0)
        struct.pack_into("<Q", mm, 34 * 8, 50)
        struct.pack_into("<Q", mm, 35 * 8, 1)
        struct.pack_into("<Q", mm, 32 * 8, seq)
        last_seq = seq
