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

def recursive_doubling_allgather(tensor):
     rank = dist.get_rank()
     world_size = dist.get_world_size()

     '''
     recursive doubling: communicate with processes of rank increasing distance away
     eg. first iteration, communicate with immediate neighbors
     second round, communicate with neighbors of distance 2, then 4, then 8, etc. until all the data is recieved
     '''

     # Allocate space for every rank's tensor
     output = torch.empty(
        (world_size,) + tensor.shape,
        dtype=tensor.dtype
     )

     #eg. for 8 nodes, there will be 3 iterations needed: distance 1, distance 2, distance 4 (reaches rest of the n-1 nodes)
     iterations = math.ceil(math.log2(world_size))
     output[rank] = tensor
     for step in range(0, iterations):
        distance = 2 ** step
        nodes = []
        if ((rank + distance) <= world_size):
            nodes.append(rank + distance)
        if ((rank - distance) >= 0):
            nodes.append(rank - distance)
        
        for node in nodes:
            send_req = dist.isend(
                output,
                dst=node
            )
            send_req.wait()
        3
        


def swing_allgather():
    pass