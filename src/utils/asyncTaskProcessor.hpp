#pragma once

#include <atomic>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <queue>
#include <thread>

namespace ger
{
  class AsyncTaskProcessor
  {
  public:
    AsyncTaskProcessor() : running(false)
    {
    }
    ~AsyncTaskProcessor()
    {
      stop();
    }

    void start()
    {
      if (!running.exchange(true))
      {
        worker = std::thread(&AsyncTaskProcessor::workerThread, this);
      }
    }
    void push(std::function<void()> func)
    {
      {
        std::lock_guard<std::mutex> lock(queue_mutex);
        queue.push(std::move(func));
      }
      condition.notify_one();
    }
    void stop()
    {
      if (running.exchange(false))
      {
        condition.notify_all();
        if (worker.joinable())
          worker.join();
      }
    }

  private:
    void workerThread()
    {
      while (running)
      {
        std::function<void()> task;
        {
          std::unique_lock<std::mutex> lock(queue_mutex);
          condition.wait(lock, [this]
                         { return !queue.empty() || !running; });
          if (!running)
            break;
          if (queue.empty())
            continue;
          task = std::move(queue.front());
          queue.pop();
        }
        task();
      }
    }

    std::queue<std::function<void()>> queue;
    std::mutex queue_mutex;
    std::condition_variable condition;
    std::thread worker;
    std::atomic<bool> running;
  };

}