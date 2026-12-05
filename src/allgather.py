import torch
import torch.distributed as dist
import math
def ring_allgather(tensor):
    rank = dist.get_rank()
    world_size = dist.get_world_size()

    # Find neighbors in the ring
    next_rank = (rank + 1) % world_size
    prev_rank = (rank - 1 + world_size) % world_size

    # Allocate space for every rank's tensor
    output = torch.empty(
        (world_size,) + tensor.shape,
        dtype=tensor.dtype
    )

    # Store our own tensor in our rank's slot
    output[rank] = tensor

    # Perform world_size - 1 communication rounds
    for step in range(world_size - 1):

        # Determine which chunk to send and receive
        send_idx = (rank - step) % world_size
        recv_idx = (rank - step - 1) % world_size

        # Allocate receive buffer
        recv_buffer = torch.empty_like(tensor)

        # Send our chunk to the next rank
        send_req = dist.isend(
            output[send_idx].contiguous(),
            dst=next_rank
        )

        # Receive a chunk from the previous rank
        recv_req = dist.irecv(
            recv_buffer,
            src=prev_rank   
        )

        # Wait for communication to finish
        send_req.wait()
        recv_req.wait()

        # Store received chunk in the correct position
        output[recv_idx] = recv_buffer

    return output

def is_power_of_two(n):
    return n > 0 and (n & (n - 1)) == 0

def recursive_doubling_allgather(tensor):
    rank = dist.get_rank()
    world_size = dist.get_world_size()

    '''
    recursive doubling: communicate with processes of rank increasing distance away
    eg. first iteration, communicate with immediate neighbors
    second round, communicate with neighbors of distance 2, then 4, then 8, etc. until all the data is recieved

    at step k our partner is rank XOR 2^k. before step k, each rank holds the contiguous
    block of 2^k chunks for its group of size 2^k, so we swap blocks and the held data doubles
    '''

    if not is_power_of_two(world_size):
        raise ValueError("recursive doubling requires a power-of-two world size")

    # Allocate space for every rank's tensor
    output = torch.empty(
        (world_size,) + tensor.shape,
        dtype=tensor.dtype
    )

    # Store our own tensor in our rank's slot
    output[rank] = tensor

    #eg. for 8 nodes, there will be 3 iterations needed: distance 1, distance 2, distance 4 (reaches rest of the n-1 nodes)
    iterations = int(math.log2(world_size))
    for step in range(iterations):
        distance = 2 ** step
        partner = rank ^ distance

        # Start of the block of chunks we hold, and of the block our partner holds
        send_start = (rank // distance) * distance
        recv_start = (partner // distance) * distance

        # Allocate receive buffer for the partner's block
        recv_buffer = torch.empty(
            (distance,) + tensor.shape,
            dtype=tensor.dtype
        )

        # Send our block to the partner
        send_req = dist.isend(
            output[send_start:send_start + distance].contiguous(),
            dst=partner
        )

        # Receive the partner's block
        recv_req = dist.irecv(
            recv_buffer,
            src=partner
        )

        # Wait for communication to finish
        send_req.wait()
        recv_req.wait()

        # Store received block in the correct position
        output[recv_start:recv_start + distance] = recv_buffer

    return output

def swing_peer(rank, step, world_size):
    '''
    swing: at step s, the distance is rho(s) = 1 - 2 + 4 - 8 + ... (s+1 terms) = 1, -1, 3, -5, 11, ...
    even ranks go forward by rho(s), odd ranks go backward, so the peers pair up
    '''
    rho = (1 - (-2) ** (step + 1)) // 3
    if rank % 2 == 0:
        return (rank + rho) % world_size
    return (rank - rho) % world_size

def swing_allgather(tensor):
    rank = dist.get_rank()
    world_size = dist.get_world_size()

    if not is_power_of_two(world_size):
        raise ValueError("swing requires a power-of-two world size")

    # Allocate space for every rank's tensor
    output = torch.empty(
        (world_size,) + tensor.shape,
        dtype=tensor.dtype
    )

    # Store our own tensor in our rank's slot
    output[rank] = tensor

    # Track which chunks every rank holds, so we know what our peer will send us.
    # Unlike recursive doubling, these chunks are not contiguous
    held = [[r] for r in range(world_size)]

    iterations = int(math.log2(world_size))
    for step in range(iterations):
        peer = swing_peer(rank, step, world_size)

        send_idx = held[rank]
        recv_idx = held[peer]

        # Allocate receive buffer for the peer's chunks
        recv_buffer = torch.empty(
            (len(recv_idx),) + tensor.shape,
            dtype=tensor.dtype
        )

        # Send all the chunks we hold to the peer (advanced indexing packs them into a new tensor)
        send_req = dist.isend(
            output[send_idx].contiguous(),
            dst=peer
        )

        # Receive all the chunks the peer holds
        recv_req = dist.irecv(
            recv_buffer,
            src=peer
        )

        # Wait for communication to finish
        send_req.wait()
        recv_req.wait()

        # Store received chunks in the correct positions
        output[recv_idx] = recv_buffer

        # Every rank merges its peer's chunks in this step
        held = [held[r] + held[swing_peer(r, step, world_size)] for r in range(world_size)]

    return output