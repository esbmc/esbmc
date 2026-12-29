int pthread_mutex_lock();
int x;
int main(void) { pthread_mutex_lock(); x = 1; return 0; }
