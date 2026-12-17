class Node:
    def __init__(self, id, links):
        self.id = id
        self.links = links

nodes = 2 * [None]
for i in range(2):
    nodes[i] = Node(i, [])
for node in nodes:
    node.links.append(node.id)
assert nodes[1].links[0] == 0
