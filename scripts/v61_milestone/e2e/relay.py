import asyncio, sys

target, port = sys.argv[1:]

async def pump(reader, writer):
    while chunk := await reader.read(65536):
        writer.write(chunk)
        await writer.drain()

async def connect(client, reply):
    try:
        origin, request = await asyncio.open_connection(target,8000)
        transfers = [asyncio.create_task(pump(client, request)), asyncio.create_task(pump(origin, reply))]
        try:
            await asyncio.wait(transfers,return_when=asyncio.FIRST_COMPLETED)
        finally:
            for task in transfers:
                task.cancel()
            await asyncio.gather(*transfers,return_exceptions=True)
            request.close()
            await request.wait_closed()
    finally:
        reply.close()
        await reply.wait_closed()

async def main():
    server = await asyncio.start_server(connect,'127.0.0.1',int(port))
    async with server:
        await server.serve_forever()

asyncio.run(main())
