-- Historical GLM requests contain the exact cached context, prompt and schema.
SELECT jsonb_object_agg(task.attributes#>>'{input,value}', llm.attributes#>>'{input,value}')
FROM experiment_runs r
JOIN traces t USING (trace_id)
JOIN spans task ON task.trace_rowid = t.id AND task.name = 'Task: task'
JOIN spans llm ON llm.trace_rowid = t.id AND llm.name = 'llm.complete'
WHERE r.experiment_id = 7;
