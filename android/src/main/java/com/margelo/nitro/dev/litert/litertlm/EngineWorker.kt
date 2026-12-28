package com.margelo.nitro.dev.litert.litertlm

import com.margelo.nitro.core.Promise
import java.util.concurrent.LinkedBlockingQueue
import java.util.concurrent.ThreadPoolExecutor
import java.util.concurrent.TimeUnit

/**
 * Runs an instance's engine work one task at a time, in call order (like the
 * iOS serial queue), so the JS thread never waits for the engine. The thread
 * exits when idle.
 */
internal class EngineWorker(threadName: String) {
    private val executor = ThreadPoolExecutor(0, 1, 30L, TimeUnit.SECONDS, LinkedBlockingQueue<Runnable>()) { task ->
        Thread(task, threadName).apply { isDaemon = true }
    }

    /** Queue [task]. The promise settles with its result, or with what it throws. */
    fun <T> run(task: () -> T): Promise<T> {
        val promise = Promise<T>()
        executor.execute {
            try {
                promise.resolve(task())
            } catch (e: Throwable) {
                promise.reject(e)
            }
        }
        return promise
    }
}
