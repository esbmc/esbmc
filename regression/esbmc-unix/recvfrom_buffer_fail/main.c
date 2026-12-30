#include <assert.h>
#include <sys/socket.h>
int main(void)
{
  char b[1024] = "abc";
  if (recvfrom(3, b, sizeof(b), 0, 0, 0) > 0)
    assert(b[0] == 'a');
}
